"""Relations: declaring one, supplying its map under its own key, and a where that reads it."""

from __future__ import annotations

import re

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import by_coordinate, override, spec_mapping

#: Snapshots grouped into periods by a relation nothing reads yet, each snapshot covering its load.
PERIODS = spec_mapping("""
dimensions:
  snapshot: {dtype: int, ordered: true}
  period: {dtype: int, ordered: true}
relations:
  period_of: {key: snapshot, values: period}
parameters:
  load: {dims: [snapshot]}
variables:
  x: {dims: [snapshot], bounds: {lower: 0, upper: 10}}
constraints:
  c: {dims: [snapshot], expression: x >= load}
objective: {sense: minimize, expression: 'sum(x, over=snapshot)'}
""")

#: A budget per period over snapshots, beside a map into months that no constraint groups by.
UNUSED_TARGET = spec_mapping("""
dimensions:
  snapshot: {dtype: int, ordered: true}
  period: {dtype: int, ordered: true}
  month: {dtype: str, ordered: true}
relations:
  period_of: {key: snapshot, values: period}
  month_of: {key: snapshot, values: month}
parameters:
  cap: {dims: [period]}
variables:
  p: {dims: [snapshot], bounds: {lower: 0, upper: 10}}
constraints:
  budget: {dims: [period], expression: 'sum(p, over=snapshot, by=period_of[period]) <= cap'}
objective: {sense: maximize, expression: 'sum(p, over=snapshot)'}
""")

#: Four lines, each sent from a bus, received at one unless it is the spur, and run at a voltage, each flow to its cap.
NETWORK = spec_mapping("""
dimensions:
  bus: {dtype: str}
  line: {dtype: str}
  kv: {dtype: int}
relations:
  send: {key: line, values: bus}
  recv: {key: line, values: bus, missing: absent}
  voltage: {key: line, values: kv}
parameters:
  cap: {dims: [line]}
  price: {dims: [line]}
variables:
  f: {dims: [line], bounds: {lower: 0, upper: cap}}
constraints:
  ceiling: {dims: [line], expression: f <= cap}
objective: {sense: maximize, expression: sum(f * price)}
""")

#: Generators on buses through a partial map, each bus meeting its load at least cost.
GENERATORS = spec_mapping("""
dimensions:
  generator: {dtype: str}
  bus: {dtype: str}
relations:
  gen_bus: {key: generator, values: bus, missing: absent}
parameters:
  cost: {dims: [generator]}
  load: {dims: [bus]}
variables:
  p: {dims: [generator], bounds: {lower: 0, upper: 10}}
constraints:
  balance: {dims: [bus], expression: 'sum(p, over=generator, by=gen_bus[bus]) >= load'}
objective: {sense: minimize, expression: sum(p * cost)}
""")

#: Lines between buses through two maps of one schema, the flow into each bus meeting its load.
TWO_MAPS = spec_mapping("""
dimensions:
  line: {}
  bus: {dtype: str}
relations:
  line_from: {key: line, values: bus}
  line_to: {key: line, values: bus}
parameters:
  flow_max: {dims: [line]}
  load: {dims: [bus]}
variables:
  f: {dims: [line], bounds: {lower: 0, upper: flow_max}}
constraints:
  served: {dims: [bus], expression: 'sum(f, over=line, by=line_to[bus]) >= load'}
objective: {sense: minimize, expression: 'sum(f, over=line)'}
""")

#: A map from periods into groups, beside a positional cost and a cap each period must reach.
GROUPED_PERIODS = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
  g: {dtype: str}
relations:
  g_of: {key: t, values: g}
parameters:
  cost: {dims: [t]}
  cap: {dims: [t]}
variables:
  x: {dims: [t], bounds: {lower: 0, upper: cap}}
constraints:
  c: {dims: [t], expression: x >= cap}
objective: {sense: minimize, expression: 'sum(x * cost, over=t)'}
""")

#: An objective that groups generators onto buses, with no entry declared over buses.
GROUPED_INTO_DRAWS = spec_mapping("""
dimensions:
  bus: {}
  generator: {}
relations:
  gen_bus: {key: generator, values: bus}
parameters:
  cost: {dims: [generator]}
variables:
  p: {dims: [generator], bounds: {lower: 0, upper: 1}}
constraints:
  c: {dims: [generator], expression: p <= 1}
objective: {sense: minimize, expression: 'sum(sum(p * cost, over=generator, by=gen_bus[bus]), over=bus)'}
""")


def periods_sources() -> dict[str, object]:
    """Three snapshots and two periods as tables, a load of 1, 2 and 3, and no map."""
    return {
        'load': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [1.0, 2.0, 3.0]}),
        'snapshot': pl.DataFrame({'snapshot': [0, 1, 2]}),
        'period': pl.DataFrame({'period': [1, 2]}),
    }


def unused_target_sources() -> dict[str, object]:
    """Three snapshots in two periods, each capped at 5, and in months whose labels are not given."""
    return {
        'snapshot': pl.DataFrame({'snapshot': [0, 1, 2]}),
        'period_of': pl.DataFrame({'snapshot': [0, 1, 2], 'period': [2030, 2030, 2050]}),
        'month_of': pl.DataFrame({'snapshot': [0, 1, 2], 'month': ['jan', 'feb', 'jan']}),
        'period': pl.DataFrame({'period': [2030, 2050]}),
        'cap': pl.DataFrame({'period': [2030, 2050], 'value': [5.0, 5.0]}),
    }


def network_sources() -> dict[str, object]:
    """Two buses, the lines between them, two voltages, and caps of 10, 20, 30 and 40 at a price of 1."""
    lines = ['ring_a', 'ring_b', 'loop', 'spur']
    return {
        'bus': pl.DataFrame({'bus': ['north', 'south']}),
        'line': pl.DataFrame({'line': lines}),
        'kv': pl.DataFrame({'kv': [220, 380]}),
        'send': pl.DataFrame({'line': lines, 'bus': ['north', 'south', 'north', 'north']}),
        'recv': pl.DataFrame({'line': ['ring_a', 'ring_b', 'loop'], 'bus': ['south', 'north', 'north']}),
        'voltage': pl.DataFrame({'line': lines, 'kv': [220, 380, 220, 380]}),
        'cap': pl.DataFrame({'line': lines, 'value': [10.0, 20.0, 30.0, 40.0]}),
        'price': pl.DataFrame({'line': lines, 'value': [1.0, 1.0, 1.0, 1.0]}),
    }


def buses_and_costs() -> dict[str, object]:
    """Two buses with loads of 5 and 4, and costs of 1, 2 and 0.5 for g1, g2 and g3, with neither the labels nor the map of generators."""
    return {
        'bus': ['north', 'south'],
        'cost': pl.DataFrame({'generator': ['g1', 'g2', 'g3'], 'value': [1.0, 2.0, 0.5]}),
        'load': pl.DataFrame({'bus': ['north', 'south'], 'value': [5.0, 4.0]}),
    }


def generators_sources() -> dict[str, object]:
    """``buses_and_costs()`` with three generators, g1 on north, g2 on south and g3 on no bus."""
    return buses_and_costs() | {
        'generator': ['g1', 'g2', 'g3'],
        'gen_bus': pl.DataFrame({'generator': ['g1', 'g2'], 'bus': ['north', 'south']}),
    }


def two_maps_sources() -> dict[str, object]:
    """Two lines, l1 from south to north and l2 back, each up to 10, and loads of 1 and 2."""
    return {
        'line': ['l1', 'l2'],
        'bus': ['north', 'south'],
        'flow_max': pl.DataFrame({'line': ['l1', 'l2'], 'value': [10.0, 10.0]}),
        'load': pl.DataFrame({'bus': ['north', 'south'], 'value': [1.0, 2.0]}),
        'line_from': pl.DataFrame({'line': ['l1', 'l2'], 'bus': ['south', 'north']}),
        'line_to': pl.DataFrame({'line': ['l1', 'l2'], 'bus': ['north', 'south']}),
    }


class TestContract:
    class TestWhatARelationMayBeNamed:
        def test_a_relation_joins_the_flat_namespace(self) -> None:
            """A parameter cannot take the name of a relation."""
            with pytest.raises(sps.errors.SpecsolveError, match="Parameter 'period_of' collides with the relation"):
                sps.check(override(PERIODS, **{'parameters.period_of': {'dims': ['snapshot']}}))

        def test_a_relation_cannot_take_a_dimensions_name(self) -> None:
            """A relation cannot take the name of a dimension."""
            with pytest.raises(sps.errors.SpecsolveError, match="Relation 'period' collides with the dimension"):
                sps.check(override(PERIODS, **{'relations.period': {'key': 'snapshot', 'values': 'period'}}))

        def test_a_by_typo_is_offered_the_relations_it_could_have_meant(self) -> None:
            """A misspelt by= names the relations on offer rather than only refusing."""
            spec = override(
                PERIODS,
                **{
                    'dimensions.bus': {'dtype': 'str'},
                    'relations.bus_of': {'key': 'snapshot', 'values': 'bus'},
                    'constraints.c': {'dims': ['bus'], 'expression': 'sum(x, over=snapshot, by=bus_ov[bus]) >= load'},
                },
            )
            with pytest.raises(
                sps.errors.SpecsolveError, match=re.escape('by=bus_ov[...]) does not name a relation')
            ) as refused:
                sps.check(spec)
            assert "'bus_of'" in str(refused.value), f'the refusal offers the relation on offer: {refused.value}'

    class TestTheAdviceCheckGivesOnADimension:
        def test_a_dimension_only_a_relation_targets_draws_no_advice(self) -> None:
            """A relation's target is reached, so check warns of nothing, and the suite raises on a warning."""
            sps.check(PERIODS)

        def test_check_advises_an_unused_dimension(self) -> None:
            """A dimension nothing spans and no relation targets is advised against."""
            with pytest.warns(sps.errors.SpecsolveWarning, match="'scenario' is never used"):
                sps.check(override(PERIODS, **{'dimensions.scenario': {'dtype': 'str'}}))

        def test_a_dimension_grouped_into_draws_no_advice(self) -> None:
            """by= lands terms on its target, so the target is an axis with nothing declared over it and no warning fires."""
            sps.check(GROUPED_INTO_DRAWS)

    class TestWhatAMapIsAndWhereItArrives:
        def test_a_map_arrives_under_its_own_name(self) -> None:
            """A relation's map is data under the relation's own name."""
            period_of = pl.DataFrame({'snapshot': [0, 1, 2], 'period': [1, 1, 2]})
            with sps.solve(PERIODS, periods_sources() | {'period_of': period_of}) as result:
                assert result.objective == pytest.approx(6.0, rel=1e-9, abs=1e-9), 'each snapshot covers its load'

        def test_a_map_that_does_not_arrive_under_its_own_name_is_refused(self) -> None:
            """A relation's map is data under the relation's own name, so a build without it is refused."""
            with pytest.raises(sps.errors.DataError, match="no data provided for relation 'period_of'"):
                sps.build(PERIODS, periods_sources()).close()

        def test_a_relation_is_single_valued_per_label(self) -> None:
            """A key the map sends to two values is refused."""
            period_of = pl.DataFrame({'snapshot': [0, 0, 1, 2], 'period': [1, 2, 1, 2]})
            with pytest.raises(sps.errors.DataError, match='more than once'):
                sps.build(PERIODS, periods_sources() | {'period_of': period_of}).close()

        def test_both_lanes_read_the_same_labels(self) -> None:
            """The linopy lane reads the period_of relation as the relational lane does."""
            from tests.differential import differential

            period_of = pl.DataFrame({'snapshot': [0, 1, 2], 'period': [1, 1, 2]})
            with differential(PERIODS, periods_sources() | {'period_of': period_of}) as run:
                assert run.result.objective == pytest.approx(6.0, rel=1e-9, abs=1e-9), 'each snapshot covers its load'

        def test_an_unused_target_still_checks_containment(self) -> None:
            """A map into a dimension no constraint groups by is checked all the same, on both lanes."""
            from tests.differential import both_lanes_refuse

            sources = unused_target_sources() | {'month': pl.DataFrame({'month': ['jan']})}
            both_lanes_refuse(UNUSED_TARGET, sources, re.escape("not 'month' labels"))

        def test_an_unused_target_without_labels_is_refused_with_the_true_reason(self) -> None:
            """The refusal names the missing labels, not data the caller may well have supplied (#488)."""
            from tests.differential import both_lanes_refuse

            message = both_lanes_refuse(UNUSED_TARGET, unused_target_sources(), re.escape('no labels of its own'))
            assert "Pass the labels of 'month'" in message, f'the refusal says how to supply the labels: {message}'

        def test_a_map_is_not_a_column_of_the_labels_it_runs_over(self) -> None:
            """A labels table may carry stray columns, but one named after a relation over it is a map somebody meant to supply."""
            generator = pl.DataFrame({'generator': ['g1', 'g2', 'g3'], 'gen_bus': ['south', 'north', None]})
            with pytest.raises(
                sps.errors.DataError, match="the labels table of dimension 'generator' carries a 'gen_bus' column"
            ):
                sps.solve(GENERATORS, generators_sources() | {'generator': generator}).close()

        def test_a_supplied_relation_reaches_the_declared_map_without_touching_the_labels(self) -> None:
            """A generator in no row of the map is on no bus, and the labels go in as a bare list."""
            with sps.solve(GENERATORS, generators_sources()) as result:
                assert result.objective == pytest.approx(13.0, rel=1e-9, abs=1e-9), (
                    'north from g1 at 1, south from g2 at 2'
                )
                assert by_coordinate(result.primal('p')) == pytest.approx(
                    {('g1',): 5.0, ('g2',): 4.0, ('g3',): 0.0}, rel=1e-9, abs=1e-9
                ), 'g3, on no bus, serves nothing however cheap'

        def test_a_partial_map_is_supplied_as_the_rows_it_has(self) -> None:
            """Absence is the absent row, and a null in a relation is refused as a null in a parameter is."""
            gen_bus = pl.DataFrame({'generator': ['g1', 'g2', 'g3'], 'bus': ['north', 'south', None]})
            with pytest.raises(
                sps.errors.DataError, match=re.escape("relation 'gen_bus' carries 1 row(s) with a null in 'bus'")
            ):
                sps.solve(GENERATORS, generators_sources() | {'gen_bus': gen_bus}).close()

        @pytest.mark.parametrize(
            ('gen_bus', 'says'),
            [
                pytest.param(
                    {'generator': ['g1'], 'gen_bus': ['north']},
                    "must carry a column per column it declares, ['generator', 'bus']",
                    id='named-after-itself-not-its-target',
                ),
                pytest.param(
                    {'generator': ['g9'], 'bus': ['north']},
                    "relation 'gen_bus' has value(s) in 'generator' that are not 'generator' labels: 'g9'",
                    id='key-is-not-a-label',
                ),
                pytest.param(
                    {'bus': ['north']},
                    "must carry a column per column it declares, ['generator', 'bus']",
                    id='no-key-column',
                ),
                pytest.param(
                    {'generator': ['g1', 'g1'], 'bus': ['north', 'south']},
                    'maps 1 key(s) more than once: generator=g1',
                    id='mapped-twice',
                ),
            ],
        )
        def test_a_supplied_relation_must_be_what_a_map_is(self, gen_bus: dict, says: str) -> None:
            """A supplied map is single-valued, keyed by labels that exist, and spelled as the pair of columns it declares."""
            with pytest.raises(sps.errors.DataError, match=re.escape(says)):
                sps.solve(GENERATORS, generators_sources() | {'gen_bus': pl.DataFrame(gen_bus)}).close()

        def test_a_supplied_relation_agrees_with_the_oracle(self) -> None:
            """Both lanes read the relation through tidy_sources, so both see it."""
            from tests.differential import differential

            with differential(GENERATORS, generators_sources()) as run:
                assert run.result.objective == pytest.approx(13.0, rel=1e-9, abs=1e-9), (
                    'north from g1 at 1, south from g2 at 2'
                )

        def test_a_supplied_relation_is_refused_the_same_way_on_both_lanes(self) -> None:
            """The checks live in tidy_sources, which both lanes read data through, so one defect is one sentence."""
            from tests.differential import both_lanes_refuse

            gen_bus = pl.DataFrame({'generator': ['g1', 'g1'], 'bus': ['north', 'south']})
            both_lanes_refuse(
                GENERATORS, generators_sources() | {'gen_bus': gen_bus}, re.escape('maps 1 key(s) more than once')
            )

        def test_a_map_alone_does_not_say_which_labels_exist(self) -> None:
            """A map may omit labels and its order is whatever was typed, so it never supplies the labels of the dimension it is over."""
            gen_bus = pl.DataFrame({'generator': ['g1', 'g2'], 'bus': ['north', 'south']})
            with pytest.raises(sps.errors.DataError, match=re.escape("has its maps (sources['gen_bus'])")):
                sps.solve(GENERATORS, buses_and_costs() | {'gen_bus': gen_bus}).close()

        def test_a_map_with_no_author_at_all_is_refused(self) -> None:
            """A relation nothing supplies is missing data, not an empty relation."""
            with pytest.raises(sps.errors.DataError, match="no data provided for relation 'gen_bus'"):
                sps.solve(GENERATORS, buses_and_costs() | {'generator': ['g1', 'g2', 'g3']}).close()

        def test_two_maps_into_one_target_each_take_their_own_key(self) -> None:
            """Two relations of identical schema are told apart by the key they arrive under."""
            with sps.solve(TWO_MAPS, two_maps_sources()) as result:
                assert result.objective == pytest.approx(3.0, rel=1e-9, abs=1e-9), 'each bus served by the line into it'

        def test_the_second_map_is_checked_as_hard_as_the_first(self) -> None:
            """The stray-column check runs per map and not per dimension."""
            line = pl.DataFrame({'line': ['l1', 'l2'], 'line_from': ['south', 'north']})
            with pytest.raises(sps.errors.DataError, match="carries a 'line_from' column"):
                sps.solve(TWO_MAPS, two_maps_sources() | {'line': line}).close()

        def test_a_supplied_map_does_not_reorder_the_labels_it_joins_onto(self) -> None:
            """A positional parameter is placed against the labels after the map is joined on, and the join may not move them."""
            sources = {
                't': pl.DataFrame({'t': [0, 1, 2]}),
                'g': ['n', 's'],
                'g_of': pl.DataFrame({'t': [0, 1, 2], 'g': ['n', 'n', 's']}),
                'cost': [1.0, 10.0, 100.0],
                'cap': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 0.0, 0.0]}),
            }
            with sps.solve(GROUPED_PERIODS, sources) as result:
                assert result.objective == pytest.approx(1.0, rel=1e-9, abs=1e-9), 'the one unit at t=0 costs 1'

    class TestAWhereThatReadsARelation:
        def test_a_where_reads_a_map_that_leaves_a_label_out(self) -> None:
            """A label the map has no row for satisfies no comparison over it, so nothing constrains snapshot 2."""
            spec = override(
                PERIODS, **{'relations.period_of.missing': 'absent', 'constraints.c.where': 'period_of == 1'}
            )
            sources = {
                'snapshot': [0, 1, 2],
                'period': pl.DataFrame({'period': [1, 2]}),
                'load': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [1.0, 2.0, 3.0]}),
                'period_of': pl.DataFrame({'snapshot': [0, 1], 'period': [1, 1]}),
            }
            with sps.solve(spec, sources) as result:
                assert result.objective == pytest.approx(3.0, rel=1e-9, abs=1e-9), 'only snapshots 0 and 1 cover a load'
                assert by_coordinate(result.primal('x')) == pytest.approx(
                    {('0',): 1.0, ('1',): 2.0, ('2',): 0.0}, rel=1e-9, abs=1e-9
                ), 'no row reaches x at snapshot 2'

        @pytest.mark.parametrize(
            ('where', 'primal'),
            [
                pytest.param('voltage == 220', {'loop': 30.0, 'ring_a': 10.0}, id='a-relation-into-an-int-dimension'),
                pytest.param(
                    'recv', {'loop': 30.0, 'ring_a': 10.0, 'ring_b': 20.0}, id='a-bare-relation-is-the-partial-case'
                ),
                pytest.param(
                    "send == 'north'", {'loop': 30.0, 'ring_a': 10.0, 'spur': 40.0}, id='a-relation-against-a-label'
                ),
                pytest.param('send != recv', {'ring_a': 10.0, 'ring_b': 20.0}, id='two-relations-over-one-dimension'),
                pytest.param('NOT voltage == 220', {'ring_b': 20.0, 'spur': 40.0}, id='negated'),
                pytest.param(
                    'voltage == 380 AND send != recv', {'ring_b': 20.0}, id='conjoined-with-a-pair-comparison'
                ),
                pytest.param(
                    "at(bus == 'north', by=send[bus])",
                    {'loop': 30.0, 'ring_a': 10.0, 'spur': 40.0},
                    id='a-condition-read-at',
                ),
                pytest.param(
                    "at(bus == 'north', by=recv[bus])", {'loop': 30.0, 'ring_b': 20.0}, id='read-at-a-partial-relation'
                ),
            ],
        )
        def test_a_where_reads_a_relation(self, where: str, primal: dict[str, float]) -> None:
            """A where reads a relation as a comparison, a bare name or at(), and a line the map leaves out satisfies none (#553)."""
            with sps.solve(override(NETWORK, **{'variables.f.where': where}), network_sources()) as result:
                assert by_coordinate(result.primal('f')) == pytest.approx(
                    {(line,): flow for line, flow in primal.items()}, rel=1e-9, abs=1e-9
                ), 'f is built at the lines the where admits, each at its cap'

        @pytest.mark.parametrize(
            ('where', 'objective'),
            [
                pytest.param('send != recv', 30.0, id='the-two-ring-lines-survive'),
                pytest.param("at(bus == 'north', by=recv[bus]) AND voltage == 220", 30.0, id='read-at-conjoined'),
                pytest.param('NOT send != recv', 70.0, id='negated-over-a-partial-relation'),
                pytest.param("recv != 'north'", 10.0, id='not-equal-over-a-null-value'),
                pytest.param('recv != send', 30.0, id='not-equal-between-two-relations'),
                pytest.param("at(bus == 'north', by=send[bus])", 80.0, id='a-condition-read-at'),
                pytest.param("NOT at(bus == 'south', by=recv[bus])", 90.0, id='negated-read-at-a-partial-relation'),
            ],
        )
        def test_a_relation_where_agrees_with_the_oracle(self, where: str, objective: float) -> None:
            """A wrong condition still solves, so the lanes must reach one objective on which rows survive, and the linopy lane has to exclude a null itself, as numpy answers None != 'north' with True (#553)."""
            from tests.differential import differential

            with differential(override(NETWORK, **{'variables.f.where': where}), network_sources()) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the caps of the lines the where admits'
                )

        def test_a_where_on_a_relation_outside_the_entrys_dimensions_is_refused(self) -> None:
            """A relation is read on the dimension it maps out of, which has to be one of the entry's."""
            ceiling = {
                'dims': ['bus'],
                'where': 'voltage == 220',
                'expression': 'sum(f, over=line, by=send[bus]) <= 100',
            }
            with pytest.raises(
                sps.errors.SpecsolveError,
                match=re.escape("where-relation 'voltage' reads dims ['line'] outside the declared dims"),
            ):
                sps.check(override(NETWORK, **{'constraints.ceiling': ceiling}))

        def test_two_relations_over_different_dims_cannot_be_compared(self) -> None:
            """No row carries both relations, so the comparison has nothing to test."""
            spec = override(
                NETWORK,
                **{
                    'dimensions.zone': {'dtype': 'str'},
                    'relations.zone_of': {'key': 'bus', 'values': 'zone'},
                    'variables.f.where': 'send != zone_of',
                },
            )
            with pytest.raises(sps.errors.SpecsolveError, match='over different dimensions'):
                sps.check(spec)

        def test_a_relation_comparison_is_checked_against_its_dtype(self) -> None:
            """voltage is an int, so a quoted label on the right is refused rather than matching nothing (#460)."""
            with pytest.raises(sps.errors.SpecsolveError, match="has dtype 'int'"):
                sps.check(override(NETWORK, **{'variables.f.where': "voltage == 'high'"}))

        def test_a_relation_compares_against_a_label_the_target_lacks(self) -> None:
            """A label no bus carries matches nothing and does not raise, so no f is built."""
            with sps.build(
                override(NETWORK, **{'variables.f.where': "send == 'atlantis'"}), network_sources()
            ) as model:
                assert model.metrics().columns == 0

        @pytest.mark.parametrize(
            'patch',
            [
                pytest.param(
                    {'relations.area': {'key': 'line', 'values': 'zone'}, 'variables.f.where': 'send != area'},
                    id='two-targets-of-the-same-dtype',
                ),
                pytest.param({'variables.f.where': 'send != voltage'}, id='two-targets-of-different-dtypes'),
            ],
        )
        def test_two_relations_into_different_label_sets_cannot_be_compared(self, patch: dict) -> None:
            """One dimension is necessary but not sufficient, since a bus label is never a zone label."""
            with pytest.raises(sps.errors.SpecsolveError, match='over the same dimension'):
                sps.check(override(NETWORK, **{'dimensions.zone': {'dtype': 'str'}, **patch}))


class TestEdgeCases:
    class TestWhatAMapIsAndWhereItArrives:
        @pytest.mark.parametrize(
            'month',
            [
                pytest.param(pl.DataFrame({'month': ['jan', 'feb']}), id='a-table'),
                pytest.param(['jan', 'feb'], id='a-bare-sequence'),
            ],
        )
        def test_a_relation_may_target_a_dimension_nothing_spans_yet(self, month: object) -> None:
            """The first build after declaring a relation, before a constraint groups into its target (#488)."""
            with sps.solve(UNUSED_TARGET, unused_target_sources() | {'month': month}) as result:
                assert result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'each period up to its cap of 5'
