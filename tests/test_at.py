"""``at()``: over ``examples/multi_period.yaml``, through a reduction, through a mapping that leaves a label out, and where it cannot be written."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import EXAMPLES_DIR, by_coordinate, in_coordinate_order, mapping_table, override, spec_mapping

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


#: Each of three units bounded above by the limit of the kind a mapping gives it, and capped at 7.
KINDS = spec_mapping("""
dimensions:
  f: {dtype: str}
  kind: {dtype: str}
mappings:
  f: {kind: {dim: kind}}
parameters:
  limit: {dims: [kind]}
variables:
  x: {dims: [f], bounds: {lower: 0, upper: 'at(limit, by=f[kind])'}}
constraints:
  c: {dims: [f], expression: x <= 7}
objective: {sense: maximize, expression: sum(x)}
""")

#: Each of three units capped by the limit of its kind read with ``missing=2``, through a mapping that may leave one out.
KINDS_CAPPED = spec_mapping("""
dimensions:
  f: {dtype: str}
  kind: {dtype: str}
mappings:
  f: {kind: {dim: kind, missing: absent}}
parameters:
  limit: {dims: [kind]}
variables:
  x: {dims: [f], bounds: {lower: 0, upper: 10}}
constraints:
  c: {dims: [f], expression: 'x <= at(limit, by=f[kind], missing=2)'}
objective: {sense: maximize, expression: sum(x)}
""")

#: A flow's take capped by its component's level plus a boost that is built only where ``gate`` holds.
BOOSTED = spec_mapping("""
dimensions:
  flow: {dtype: str}
  component: {dtype: str}
mappings:
  flow: {component: {dim: component}}
parameters:
  gate: {dims: [component], dtype: bool}
variables:
  level: {dims: [component], bounds: {lower: 0, upper: 10}}
  boost: {dims: [component], where: gate, bounds: {lower: 0, upper: 10}}
  take: {dims: [flow], bounds: {lower: 0, upper: 10}}
constraints:
  link: {dims: [flow], expression: 'take <= at(level + boost, by=flow[component], missing=0)'}
objective: {sense: maximize, expression: 'sum(take) - 0.5 * sum(level) - 0.5 * sum(boost)'}
""")

#: A flow per generator and bus bounded by the rating of the connection that lists the pair.
RATED = spec_mapping("""
dimensions:
  generator: {dtype: str}
  bus: {dtype: str}
  connection: {over: [generator, bus], missing: absent}
parameters:
  rating: {dims: [connection]}
variables:
  p: {dims: [generator, bus], bounds: {lower: 0, upper: 'at(rating, by=connection[generator, bus])'}}
constraints:
  c: {dims: [generator, bus], expression: p <= 7}
objective: {sense: maximize, expression: sum(p)}
""")

#: What each connection sends, read onto every unit and port with ``missing=0``.
SENT = spec_mapping("""
dimensions:
  unit: {dtype: str}
  port: {dtype: str}
  connection: {over: [unit, port], missing: absent}
variables:
  sent: {dims: [connection], bounds: {lower: 0}}
constraints:
  send_limit: {dims: [unit, port], expression: 'at(sent, by=connection[port, unit], missing=0) <= 1'}
objective: {sense: maximize, expression: sum(sent)}
""")


def _dangling_sources() -> dict:
    """Three flows, of which ``flow.component`` maps ``f1`` and ``f2`` to ``c1`` and leaves ``f3`` out."""
    return {
        'flow': pl.DataFrame({'flow': ['f1', 'f2', 'f3']}),
        'flow.component': pl.DataFrame({'flow': ['f1', 'f2'], 'component': ['c1', 'c1']}),
        'component': ['c1', 'c2'],
    }


def _three_on_two(**more: object) -> dict:
    """Units a, b and c of kinds main, spare and main, with a limit of 4 for main and 1 for spare."""
    return {
        'f': ['a', 'b', 'c'],
        'kind': ['main', 'spare'],
        'f.kind': pl.DataFrame({'f': ['a', 'b', 'c'], 'kind': ['main', 'spare', 'main']}),
        'limit': pl.DataFrame({'kind': ['main', 'spare'], 'value': [4.0, 1.0]}),
        **more,
    }


def _b_has_no_kind(**more: object) -> dict:
    """Units a, b and c, of which the mapping gives a and c the kind main and b none, with a limit of 4 for main."""
    return {
        'f': ['a', 'b', 'c'],
        'kind': ['main'],
        'f.kind': pl.DataFrame({'f': ['a', 'c'], 'kind': ['main', 'main']}),
        'limit': pl.DataFrame({'kind': ['main'], 'value': [4.0]}),
        **more,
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

    class TestABoundLookedUpThroughAMapping:
        @pytest.mark.parametrize(
            ('patch', 'sources', 'objective', 'x', 'why'),
            [
                pytest.param(
                    {},
                    _three_on_two(),
                    9.0,
                    [4.0, 1.0, 4.0],
                    "each unit takes the limit of its kind, so a and c run to main's 4 and b to spare's 1",
                    id='upper',
                ),
                pytest.param(
                    {
                        'variables.x.bounds': {'lower': 'at(limit, by=f[kind])', 'upper': 10},
                        'objective.sense': 'minimize',
                    },
                    _three_on_two(),
                    9.0,
                    [4.0, 1.0, 4.0],
                    "each unit takes the limit of its kind, so a and c sit at main's 4 and b at spare's 1",
                    id='lower',
                ),
                pytest.param(
                    {'mappings.f.kind.missing': 'absent'},
                    _three_on_two(**{'f.kind': pl.DataFrame({'f': ['a', 'c'], 'kind': ['main', 'main']})}),
                    15.0,
                    [4.0, 7.0, 4.0],
                    "under missing absent on the mapping, b has no kind and so no upper bound, and runs to the constraint's 7",
                    id='a-mapping-short-of-a-key-leaves-the-side-open',
                ),
                pytest.param(
                    {'parameters.limit.missing': 0},
                    _three_on_two(limit=pl.DataFrame({'kind': ['main'], 'value': [4.0]})),
                    8.0,
                    [4.0, 0.0, 4.0],
                    'spare has no limit row and missing 0 stands in for it, so b is capped at 0 rather than left open',
                    id='a-parameter-short-of-a-label-reads-its-missing-value',
                ),
                pytest.param(
                    {'parameters.limit.missing': 'absent'},
                    _three_on_two(limit=pl.DataFrame({'kind': ['main'], 'value': [4.0]})),
                    15.0,
                    [4.0, 7.0, 4.0],
                    "spare has no limit row under missing absent, so b has no upper bound and runs to the constraint's 7",
                    id='an-absent-parameter-leaves-the-side-open',
                ),
                pytest.param(
                    {
                        'dimensions.t': {'dtype': 'int'},
                        'parameters.limit.dims': ['kind', 't'],
                        'variables.x.dims': ['f', 't'],
                        'constraints.c.dims': ['f', 't'],
                    },
                    _three_on_two(
                        t=[0, 1],
                        limit=pl.DataFrame(
                            {
                                'kind': ['main', 'main', 'spare', 'spare'],
                                't': [0, 1, 0, 1],
                                'value': [4.0, 2.0, 1.0, 3.0],
                            }
                        ),
                    ),
                    16.0,
                    [4.0, 2.0, 1.0, 3.0, 4.0, 2.0],
                    "the limit varies by hour as well as kind, so each unit takes its kind's limit at each hour",
                    id='a-parameter-over-a-dimension-the-lookup-keeps',
                ),
            ],
        )
        def test_a_bound_looked_up_through_a_mapping_caps_each_key_at_its_label(
            self, patch: dict, sources: dict, objective: float, x: list[float], why: str
        ) -> None:
            """A bound read through a mapping holds each key at the value of the label it is given, and is open where none is read."""
            from tests.differential import differential

            with differential(override(KINDS, **patch), sources) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), why
                assert in_coordinate_order(run.result.primal('x')) == pytest.approx(x, rel=1e-9, abs=1e-9), why

        def test_a_bound_spread_onto_the_members_of_a_dimension_is_open_at_a_pair_it_does_not_list(self) -> None:
            """A rating per connection bounds the flow at each pair it lists, and g2 at a has no connection and runs to the constraint's 7."""
            listed = {'generator': ['g1', 'g1', 'g2'], 'bus': ['a', 'b', 'b']}
            sources = {
                'generator': ['g1', 'g2'],
                'bus': ['a', 'b'],
                'connection': pl.DataFrame(listed),
                'rating': pl.DataFrame(
                    {
                        'connection': [{'bus': bus, 'generator': g} for g, bus in zip(*listed.values(), strict=True)],
                        'value': [1.0, 2.0, 3.0],
                    }
                ),
            }
            with sps.solve(RATED, sources) as result:
                assert result.objective == pytest.approx(13.0, rel=1e-9, abs=1e-9), (
                    'the three ratings and the 7 at (a, g2)'
                )
                assert by_coordinate(result.primal('p')) == pytest.approx(
                    {('a', 'g1'): 1.0, ('a', 'g2'): 7.0, ('b', 'g1'): 2.0, ('b', 'g2'): 3.0}, rel=1e-9, abs=1e-9
                ), 'each listed pair at its rating, and (a, g2), which no connection lists, at the constraint'

        def test_a_sweep_over_the_looked_up_parameter_moves_the_bound(self) -> None:
            """Each scenario's limit reaches the bound it is looked up into, so the two solves cap the units differently."""
            sources = _three_on_two(
                limit=pl.DataFrame(
                    {
                        'scenario': ['low', 'low', 'high', 'high'],
                        'kind': ['main', 'spare', 'main', 'spare'],
                        'value': [1.0, 1.0, 4.0, 2.0],
                    }
                )
            )
            runs = sps.solve_over(KINDS, sources, sps.EachLabel('scenario'))
            assert runs.keys == ['high', 'low'], 'the keys of the sweep, in the order it holds them'
            assert runs.records['objective'].to_list() == pytest.approx([10.0, 3.0], rel=1e-9, abs=1e-9), (
                'high caps the units at 4, 2 and 4, and low at 1 each'
            )

    class TestALookupWithAMissingValue:
        @pytest.mark.parametrize(
            ('expression', 'rows', 'objective', 'why'),
            [
                pytest.param(
                    'take <= at(level, by=flow[component], missing=0)',
                    3,
                    0.0,
                    'f3 maps to no component, so at(level, missing=0) is 0 there and caps take[f3] at 0 rather than dropping its row',
                    id='over-a-variable',
                ),
                pytest.param(
                    'take <= at(level, by=flow[component])',
                    2,
                    10.0,
                    "without missing=, f3's lookup is absent and its row with it, so take[f3] runs to its bound of 10",
                    id='without-it-the-row-is-absent',
                ),
            ],
        )
        def test_a_lookup_with_a_missing_value_keeps_the_row_where_it_reads_nothing(
            self, expression: str, rows: int, objective: float, why: str
        ) -> None:
            """A lookup with a missing value reads it where the mapping gives no label, so the row it stands in stays."""
            from tests.differential import differential

            spec = override(DANGLING, **{'constraints.link.expression': expression})
            with differential(spec, _dangling_sources()) as run:
                assert run.relational.metrics().rows == rows, why
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), why

        @pytest.mark.parametrize(
            ('patch', 'sources', 'objective', 'x', 'why'),
            [
                pytest.param(
                    {},
                    _b_has_no_kind(),
                    10.0,
                    [4.0, 2.0, 4.0],
                    'b has no kind, so at(limit, missing=2) reads 2 there and caps x[b] at 2 instead of leaving it to its bound of 10',
                    id='a-key-the-mapping-gives-no-label',
                ),
                pytest.param(
                    {'mappings.f.kind.missing': 'refused', 'parameters.limit.missing': 'absent'},
                    _three_on_two(limit=pl.DataFrame({'kind': ['main'], 'value': [4.0]})),
                    10.0,
                    [4.0, 2.0, 4.0],
                    "spare has no limit under missing absent, so b's lookup reads 2 rather than dropping its row",
                    id='an-absent-parameter',
                ),
                pytest.param(
                    {
                        'mappings.f.kind.missing': 'refused',
                        'parameters.bonus': {'dims': ['kind'], 'missing': 'absent'},
                        'constraints.c.expression': 'x <= at(limit + bonus, by=f[kind], missing=2)',
                    },
                    _three_on_two(
                        limit=pl.DataFrame({'kind': ['main', 'spare'], 'value': [4.0, 6.0]}),
                        bonus=pl.DataFrame({'kind': ['main'], 'value': [1.0]}),
                    ),
                    12.0,
                    [5.0, 2.0, 5.0],
                    "spare's bonus is absent, so the whole sum is and b reads 2 rather than its limit, while a and c read 4 + 1",
                    id='a-sum-one-part-of-which-is-absent',
                ),
                pytest.param(
                    {'constraints.c.expression': 'x <= 8 / at(limit, by=f[kind], missing=2)'},
                    _b_has_no_kind(),
                    8.0,
                    [2.0, 4.0, 2.0],
                    'the 2 is written at b rather than left sparse, so 8 divided by it caps x[b] at 4 and is not refused as a missing divisor',
                    id='a-divisor',
                ),
                pytest.param(
                    {'constraints.c.expression': 'x <= 3 ** at(limit, by=f[kind], missing=0)'},
                    _b_has_no_kind(),
                    21.0,
                    [10.0, 1.0, 10.0],
                    'a fill of 0 is written too, so 3 to its power is 1 at b rather than 0, and a and c run to their bound of 10 under 81',
                    id='a-zero-under-a-power',
                ),
                pytest.param(
                    {
                        'variables.x.bounds': {'lower': 0, 'upper': 'at(limit, by=f[kind], missing=2)'},
                        'constraints.c.expression': 'x <= 7',
                    },
                    _b_has_no_kind(),
                    10.0,
                    [4.0, 2.0, 4.0],
                    'b has no kind, so its upper bound reads 2 rather than being left open',
                    id='a-bound',
                ),
            ],
        )
        def test_a_lookup_with_a_missing_value_reads_that_value_where_it_reads_nothing(
            self, patch: dict, sources: dict, objective: float, x: list[float], why: str
        ) -> None:
            """Where a lookup reads nothing, a missing label or an absent operand, it reads its missing value in every position."""
            from tests.differential import differential

            with differential(override(KINDS_CAPPED, **patch), sources) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), why
                assert in_coordinate_order(run.result.primal('x')) == pytest.approx(x, rel=1e-9, abs=1e-9), why

        def test_a_read_of_a_lookup_with_a_missing_value_has_a_value_at_every_key(self) -> None:
            """A read of the lookup has a value at every key, the fill where the mapping gives none."""
            spec = override(KINDS_CAPPED, variables={}, constraints={}, objective=None)
            read = sps.evaluate(spec, _b_has_no_kind(), 'at(limit, by=f[kind], missing=2)')
            assert by_coordinate(read) == {('a',): 4.0, ('b',): 2.0, ('c',): 4.0}, (
                "a and c read main's 4, and b, which has no kind, the fill"
            )

        def test_a_spread_with_a_missing_value_has_a_row_at_every_pair_of_members(self) -> None:
            """connection lists no pair of u3, so with missing=0 its row reads 0 <= 1 and stays, one row per unit and port."""
            sources = {
                'unit': ['u1', 'u2', 'u3'],
                'port': ['p1'],
                'connection': pl.DataFrame({'unit': ['u1', 'u2'], 'port': ['p1', 'p1']}),
            }
            with sps.solve(SENT, sources) as result:
                assert result.metrics.rows == 3, 'a row of send_limit at each unit and port, u3 included'
                assert result.objective == pytest.approx(2.0, rel=1e-9, abs=1e-9), 'u1 and u2 each send 1'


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

    class TestALookupWithAMissingValue:
        def test_a_lookup_with_a_missing_value_reads_it_where_one_variable_of_its_operand_is_absent(self) -> None:
            """boost is not built at c2, so level + boost is absent there and f2's lookup reads 0 rather than level[c2] alone."""
            from tests.differential import differential

            sources = {
                'flow': ['f1', 'f2'],
                'component': ['c1', 'c2'],
                'flow.component': pl.DataFrame({'flow': ['f1', 'f2'], 'component': ['c1', 'c2']}),
                'gate': pl.DataFrame({'component': ['c1', 'c2'], 'value': [True, False]}),
            }
            with differential(BOOSTED, sources) as run:
                assert run.result.objective == pytest.approx(5.0, rel=1e-9, abs=1e-9), 'f1 takes 10 for a level of 10'
                assert in_coordinate_order(run.result.primal('take')) == pytest.approx(
                    [10.0, 0.0], rel=1e-9, abs=1e-9
                ), 'f1 runs to 10 and f2 reads the fill of 0'
