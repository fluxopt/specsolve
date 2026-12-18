"""``at()``: over ``examples/multi_period.yaml``, through a reduction, through a mapping that leaves a label out, and where it cannot be written."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import EXAMPLES_DIR, by_coordinate, mapping_table, override, spec_mapping

MULTI_PERIOD = EXAMPLES_DIR / 'multi_period.yaml'

SNAPSHOTS = [0, 1, 2, 3, 4, 5]
PERIOD_OF = [2030, 2030, 2030, 2030, 2050, 2050]
GENERATORS = ['wind', 'gas']

#: A flow reads its component's level through a mapping that leaves ``f3`` out.
DANGLING = spec_mapping("""
dimensions:
  flow: {dtype: str}
  component: {dtype: str}
mappings:
  flow: {component: {dim: component, missing: absent}}
variables:
  level: {dims: [component], bounds: {lower: 0, upper: 10}}
  take: {dims: [flow], bounds: {lower: 0, upper: 10}}
constraints:
  link: {dims: [flow], expression: 'take <= at(level, by=flow[component])'}
objective: {sense: maximize, expression: 'sum(take, over=flow) - 1000 * sum(level, over=component)'}
""")

#: A pullback of a variable plus a constant, along a mapping from ``k`` into ``h``.
AT_A_CONSTANT = spec_mapping("""
dimensions:
  h: {dtype: str}
  k: {dtype: str}
mappings:
  k: {h: {dim: h}}
variables:
  x: {dims: [h], bounds: {lower: 0, upper: 1}}
constraints:
  c: {dims: [k], expression: 'at(x + 3, by=k[h]) <= 5'}
objective: {sense: maximize, expression: sum(x)}
""")

#: ``DANGLING`` over two more dimensions, with the pullback shifted along ``t``.
PULLBACK_INTO_SHIFT = spec_mapping("""
dimensions:
  flow: {dtype: str}
  component: {dtype: str}
  t: {dtype: int, ordered: true}
  u: {dtype: str}
mappings:
  flow: {component: {dim: component, missing: absent}}
variables:
  level: {dims: [component, t, u], bounds: {lower: 0, upper: 10}}
  take: {dims: [flow, t, u], bounds: {lower: 0, upper: 10}}
constraints:
  link:
    dims: [flow, t, u]
    expression: 'take <= shift(at(level, by=flow[component]), along=t, offset=1, edge=0)'
objective:
  sense: maximize
  expression: >-
    sum(sum(sum(take, over=flow), over=t), over=u)
    - 1000 * sum(sum(sum(level, over=component), over=t), over=u)
""")

#: A binary per component that gates the rate of each of its flows.
GATED = spec_mapping("""
dimensions:
  flow: {dtype: str}
  component: {dtype: str}
  t: {dtype: int, ordered: true}
mappings:
  flow: {component: {dim: component}}
parameters:
  cost: {dims: [flow]}
  oncost: {dims: [component]}
variables:
  rate: {dims: [flow, t], bounds: {lower: 0, upper: 10}}
  'on': {dims: [component, t], domain: binary}
constraints:
  gate: {dims: [flow, t], expression: 'rate <= at(on, by=flow[component]) * 10'}
  need: {dims: [t], expression: 'sum(rate, over=flow) >= 12'}
objective: {sense: minimize, expression: sum(rate * cost) + sum(on * oncost)}
""")

#: A pullback read in a row of its own and summed back over flow in another.
THROUGH_A_REDUCTION = spec_mapping("""
dimensions:
  flow: {dtype: str}
  component: {dtype: str}
mappings:
  flow: {component: {dim: component}}
parameters:
  cost: {dims: [flow]}
  share: {dims: [flow]}
variables:
  level: {dims: [component], bounds: {lower: 0, upper: 10}}
  take: {dims: [flow], bounds: {lower: 0, upper: 10}}
constraints:
  draw: {dims: [], expression: 'sum(at(level, by=flow[component]) * share, over=flow) >= 9'}
  link: {dims: [flow], expression: 'take <= at(level, by=flow[component])'}
objective: {sense: minimize, expression: sum(level * 1.0) + sum(take * cost)}
""")

#: A flow reads a level over a pair of labels, through a mapping that leaves ``f3`` out.
PAIRED = spec_mapping("""
dimensions:
  flow: {dtype: str}
  component: {dtype: str}
  kind: {dtype: str}
mappings:
  flow: {component: {dim: component, missing: absent}, kind: {dim: kind, missing: absent}}
variables:
  level: {dims: [component, kind], bounds: {lower: 0, upper: 10}}
  take: {dims: [flow], bounds: {lower: 0, upper: 10}}
constraints:
  link: {dims: [flow], expression: 'take <= at(level, by=flow[component, kind])'}
objective: {sense: maximize, expression: 'sum(take, over=flow) - 1000 * sum(sum(level, over=component), over=kind)'}
""")


def _dangling_sources() -> dict:
    """Three flows, of which ``flow.component`` maps ``f1`` and ``f2`` to ``c1`` and leaves ``f3`` out."""
    return {
        'flow': pl.DataFrame({'flow': ['f1', 'f2', 'f3']}),
        'flow.component': pl.DataFrame({'flow': ['f1', 'f2'], 'component': ['c1', 'c1']}),
        'component': ['c1', 'c2'],
    }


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


class TestContract:
    class TestTheModelsAPullbackMakesSayable:
        def test_the_multi_period_page_number(self):
            """2030 splits its build, and 2050, every snapshot weighing four hours, builds wind alone, as the page says."""
            sources = {
                'snapshot': pl.DataFrame({'snapshot': SNAPSHOTS}),
                'snapshot.period': pl.DataFrame({'snapshot': SNAPSHOTS, 'period': [2030] * 4 + [2050] * 2}),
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

        def test_one_binary_gates_every_flow_of_its_component(self):
            """A per-component binary is read on each of that component's flows, so c1 alone runs and gates f1 and f2 (#185)."""
            sources = {
                't': [0, 1],
                'flow': pl.DataFrame({'flow': ['f1', 'f2', 'f3']}),
                'flow.component': pl.DataFrame({'flow': ['f1', 'f2', 'f3'], 'component': ['c1', 'c1', 'c2']}),
                'component': pl.DataFrame({'component': ['c1', 'c2']}),
                'cost': pl.DataFrame({'flow': ['f1', 'f2', 'f3'], 'value': [1.0, 2.0, 1.5]}),
                'oncost': pl.DataFrame({'component': ['c1', 'c2'], 'value': [5.0, 7.0]}),
            }
            with sps.solve(GATED, sources) as result:
                assert result.objective == pytest.approx(38.0, rel=1e-9, abs=1e-9), (
                    'c1 runs at both times, and f1 and f2 carry the need'
                )
                assert by_coordinate(result.primal('on')) == pytest.approx(
                    {('c1', '0'): 1.0, ('c1', '1'): 1.0, ('c2', '0'): 0.0, ('c2', '1'): 0.0}, rel=1e-9, abs=1e-9
                ), 'c1 runs at both times and c2 at neither'
                assert by_coordinate(result.primal('rate')) == pytest.approx(
                    {
                        ('f1', '0'): 10.0,
                        ('f1', '1'): 10.0,
                        ('f2', '0'): 2.0,
                        ('f2', '1'): 2.0,
                        ('f3', '0'): 0.0,
                        ('f3', '1'): 0.0,
                    },
                    rel=1e-9,
                    abs=1e-9,
                ), 'f1 runs full and f2 tops it up to 12, both gated by c1'

    class TestWhereAPullbackHasNothingToRead:
        def test_at_through_a_null_mapping_takes_the_row_with_it(self):
            """A flow mapping nowhere has no value to read, so its row is not built and take[f3] is limited by its own bound (#897)."""
            from tests.differential import differential

            with differential(DANGLING, _dangling_sources()) as run:
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), (
                    'take[f3] is limited by its own bound alone'
                )
                labels = run.model.constraints['link'].labels
                assert int((labels != -1).sum()) == 2, 'the linopy lane builds a row of link for f1 and f2 alone'
                assert labels.values.ravel()[2] == -1, 'and none at f3'

        def test_at_through_a_null_mapping_agrees_between_lanes(self):
            """The relational lane builds the two rows the linopy lane does, and the LP file re-solves to them (#897, #968)."""
            from tests.differential import differential

            with differential(DANGLING, _dangling_sources(), lp=True) as run:
                assert run.relational.metrics().rows == 2, 'a row of link for f1 and f2 alone'
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), (
                    'take[f3] is limited by its own bound alone'
                )

        def test_at_over_a_narrowed_variable_takes_the_row_with_it(self):
            """A pullback carries the condition under it and not only the mapping's own gaps, so f3 reads an absent level (#968)."""
            from tests.differential import differential

            spec = override(
                DANGLING, **{'parameters.usable': {'dims': ['component']}, 'variables.level.where': 'usable > 0'}
            )
            sources = {
                'flow': pl.DataFrame({'flow': ['f1', 'f2', 'f3']}),
                'flow.component': pl.DataFrame({'flow': ['f1', 'f2', 'f3'], 'component': ['c1', 'c1', 'c2']}),
                'component': ['c1', 'c2'],
                'usable': pl.DataFrame({'component': ['c1', 'c2'], 'value': [1.0, 0.0]}),
            }
            with differential(spec, sources, lp=True) as run:
                assert run.relational.metrics().rows == 2, 'a row of link for f1 and f2 alone, as c2 is not usable'
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), (
                    'take[f3] is limited by its own bound alone'
                )


class TestRefusals:
    class TestWhereAPullbackCannotBeWritten:
        def test_a_constant_without_the_looked_up_dimension_is_refused_by_name(self):
            """A constant beside the variable carries no row of the dimension at reads, and the refusal names the operator."""
            sources = {'h': ['h1'], 'k': ['k1', 'k2'], 'k.h': pl.DataFrame({'k': ['k1', 'k2'], 'h': ['h1', 'h1']})}
            with pytest.raises(
                sps.errors.SpecsolveError, match=r"at\(by=\) acts along \['h'\].*specsolve cannot build that"
            ):
                sps.solve(AT_A_CONSTANT, sources)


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

        def test_at_agrees_with_the_oracle_through_a_reduction(self):
            """A pullback summed back over flow brings two copies of one column into a row, and they add."""
            from tests.differential import differential

            sources = {
                'flow': pl.DataFrame({'flow': ['f1', 'f2', 'f3']}),
                'flow.component': pl.DataFrame({'flow': ['f1', 'f2', 'f3'], 'component': ['c1', 'c1', 'c2']}),
                'component': ['c1', 'c2'],
                'cost': pl.DataFrame({'flow': ['f1', 'f2', 'f3'], 'value': [1.0, 2.0, 1.5]}),
                'share': pl.DataFrame({'flow': ['f1', 'f2', 'f3'], 'value': [1.0, 2.0, 3.0]}),
            }
            with differential(THROUGH_A_REDUCTION, sources) as run:
                assert run.result.objective == pytest.approx(3.0, rel=1e-9, abs=1e-9), (
                    'the two copies of one column add'
                )

    class TestWhereAPullbackHasNothingToRead:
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
                'k': pl.DataFrame(schema={'k': pl.String}),
                'g.k': pl.DataFrame(schema={'g': pl.String, 'k': pl.String}),
                'cap': pl.DataFrame(schema={'k': pl.String, 'value': pl.Float64}),
            }
            with differential(spec, sources) as run:
                assert run.oracle == pytest.approx(10.0), 'no row reads a cap, so each y runs to its bound of 5'

        def test_a_pullbacks_absence_reaches_a_shift_that_spans_more_dims(self):
            """An absence that arrived before the shift is not the edge, so it is not filled and f3 keeps no row at either t (#987)."""
            from tests.differential import differential

            sources = _dangling_sources() | {'t': [0, 1], 'u': ['a', 'b']}
            with differential(PULLBACK_INTO_SHIFT, sources, lp=True) as run:
                assert run.relational.metrics().rows == 8, (
                    'a row of link for f1 and f2 at each t and u, and none for f3'
                )
                assert run.result.objective == pytest.approx(40.0, rel=1e-9, abs=1e-9), (
                    'f3 keeps no row at either t, so its take runs to its bound'
                )

        def test_at_through_a_pair_the_mapping_leaves_out_takes_the_row_with_it(self):
            """A pullback reads a tuple of labels, so one null anywhere leaves nothing and f3 has no row."""
            from tests.differential import differential

            placed = pl.DataFrame({'flow': ['f1', 'f2'], 'component': ['c1', 'c1'], 'kind': ['k1', 'k1']})
            sources = {
                'flow': pl.DataFrame({'flow': ['f1', 'f2', 'f3']}),
                'flow.component': placed,
                'flow.kind': placed,
                'component': ['c1', 'c2'],
                'kind': ['k1'],
            }
            with differential(PAIRED, sources, lp=True) as run:
                assert run.relational.metrics().rows == 2, 'a row of link for f1 and f2 alone'
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), (
                    'take[f3] is limited by its own bound alone'
                )
