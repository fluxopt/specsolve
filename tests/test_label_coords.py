"""Mappings: declaring one, supplying it under `subject.mapping`, and a where that reads it."""

from __future__ import annotations

import re

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import by_coordinate, override, spec_mapping

#: Snapshots grouped into periods by a mapping nothing reads yet, each snapshot covering its load.
PERIODS = spec_mapping("""
dimensions:
  snapshot: {dtype: int, ordered: true}
  period: {dtype: int, ordered: true}
mappings:
  snapshot:
    period: {dim: period}
parameters:
  load: {dims: [snapshot]}
variables:
  x: {dims: [snapshot], bounds: {lower: 0, upper: 10}}
constraints:
  c: {dims: [snapshot], expression: x >= load}
objective: {sense: minimize, expression: 'sum(x, over=snapshot)'}
""")

#: A budget per period over snapshots, beside a mapping into months that no constraint groups by.
UNUSED_TARGET = spec_mapping("""
dimensions:
  snapshot: {dtype: int, ordered: true}
  period: {dtype: int, ordered: true}
  month: {dtype: str, ordered: true}
mappings:
  snapshot:
    period: {dim: period}
    month: {dim: month}
parameters:
  cap: {dims: [period]}
variables:
  p: {dims: [snapshot], bounds: {lower: 0, upper: 10}}
constraints:
  budget: {dims: [period], expression: 'sum(p, over=snapshot, by=snapshot[period]) <= cap'}
objective: {sense: maximize, expression: 'sum(p, over=snapshot)'}
""")

#: Four lines, each sent from a bus, received at one unless it is the spur, and run at a voltage, each flow to its cap.
NETWORK = spec_mapping("""
dimensions:
  bus: {dtype: str}
  line: {dtype: str}
  kv: {dtype: int}
mappings:
  line:
    send: {dim: bus}
    recv: {dim: bus, missing: absent}
    kv: {dim: kv}
parameters:
  cap: {dims: [line]}
  price: {dims: [line]}
variables:
  f: {dims: [line], bounds: {lower: 0, upper: cap}}
constraints:
  ceiling: {dims: [line], expression: f <= cap}
objective: {sense: maximize, expression: sum(f * price)}
""")

#: Generators on buses through a partial mapping, each bus meeting its load at least cost.
GENERATORS = spec_mapping("""
dimensions:
  generator: {dtype: str}
  bus: {dtype: str}
mappings:
  generator:
    bus: {dim: bus, missing: absent}
parameters:
  cost: {dims: [generator]}
  load: {dims: [bus]}
variables:
  p: {dims: [generator], bounds: {lower: 0, upper: 10}}
constraints:
  balance: {dims: [bus], expression: 'sum(p, over=generator, by=generator[bus]) >= load'}
objective: {sense: minimize, expression: sum(p * cost)}
""")

#: Lines between buses through two mappings into one dimension, the flow into each bus meeting its load.
TWO_MAPS = spec_mapping("""
dimensions:
  line: {}
  bus: {dtype: str}
mappings:
  line:
    line_from: {dim: bus}
    line_to: {dim: bus}
parameters:
  flow_max: {dims: [line]}
  load: {dims: [bus]}
variables:
  f: {dims: [line], bounds: {lower: 0, upper: flow_max}}
constraints:
  served: {dims: [bus], expression: 'sum(f, over=line, by=line[line_to]) >= load'}
objective: {sense: minimize, expression: 'sum(f, over=line)'}
""")

#: A mapping from periods into groups, beside a positional cost and a cap each period must reach.
GROUPED_PERIODS = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
  g: {dtype: str}
mappings:
  t:
    g: {dim: g}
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
mappings:
  generator:
    bus: {dim: bus}
parameters:
  cost: {dims: [generator]}
variables:
  p: {dims: [generator], bounds: {lower: 0, upper: 1}}
constraints:
  c: {dims: [generator], expression: p <= 1}
objective: {sense: minimize, expression: 'sum(sum(p * cost, over=generator, by=generator[bus]), over=bus)'}
""")


def periods_sources() -> dict[str, object]:
    """Three snapshots and two periods as tables, a load of 1, 2 and 3, and no mapping."""
    return {
        'load': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [1.0, 2.0, 3.0]}),
        'snapshot': pl.DataFrame({'snapshot': [0, 1, 2]}),
        'period': pl.DataFrame({'period': [1, 2]}),
    }


def unused_target_sources() -> dict[str, object]:
    """Three snapshots in two periods, each capped at 5, and in months whose labels are not given."""
    return {
        'snapshot': pl.DataFrame({'snapshot': [0, 1, 2]}),
        'snapshot.period': pl.DataFrame({'snapshot': [0, 1, 2], 'period': [2030, 2030, 2050]}),
        'snapshot.month': pl.DataFrame({'snapshot': [0, 1, 2], 'month': ['jan', 'feb', 'jan']}),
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
        'line.send': pl.DataFrame({'line': lines, 'send': ['north', 'south', 'north', 'north']}),
        'line.recv': pl.DataFrame({'line': ['ring_a', 'ring_b', 'loop'], 'recv': ['south', 'north', 'north']}),
        'line.kv': pl.DataFrame({'line': lines, 'kv': [220, 380, 220, 380]}),
        'cap': pl.DataFrame({'line': lines, 'value': [10.0, 20.0, 30.0, 40.0]}),
        'price': pl.DataFrame({'line': lines, 'value': [1.0, 1.0, 1.0, 1.0]}),
    }


def buses_and_costs() -> dict[str, object]:
    """Two buses with loads of 5 and 4, and costs of 1, 2 and 0.5 for g1, g2 and g3, with neither the labels nor the mapping of generators."""
    return {
        'bus': ['north', 'south'],
        'cost': pl.DataFrame({'generator': ['g1', 'g2', 'g3'], 'value': [1.0, 2.0, 0.5]}),
        'load': pl.DataFrame({'bus': ['north', 'south'], 'value': [5.0, 4.0]}),
    }


def generators_sources() -> dict[str, object]:
    """``buses_and_costs()`` with three generators, g1 on north, g2 on south and g3 on no bus."""
    return buses_and_costs() | {
        'generator': ['g1', 'g2', 'g3'],
        'generator.bus': pl.DataFrame({'generator': ['g1', 'g2'], 'bus': ['north', 'south']}),
    }


def two_maps_sources() -> dict[str, object]:
    """Two lines, l1 from south to north and l2 back, each up to 10, and loads of 1 and 2."""
    return {
        'line': ['l1', 'l2'],
        'bus': ['north', 'south'],
        'flow_max': pl.DataFrame({'line': ['l1', 'l2'], 'value': [10.0, 10.0]}),
        'load': pl.DataFrame({'bus': ['north', 'south'], 'value': [1.0, 2.0]}),
        'line.line_from': pl.DataFrame({'line': ['l1', 'l2'], 'line_from': ['south', 'north']}),
        'line.line_to': pl.DataFrame({'line': ['l1', 'l2'], 'line_to': ['north', 'south']}),
    }


class TestContract:
    class TestWhatAMappingMayBeNamed:
        def test_a_mapping_cannot_take_the_name_of_a_dimension_it_is_not_into(self) -> None:
            """A mapping named after a dimension holds labels of that dimension, so one named after another is refused."""
            spec = override(
                PERIODS, **{'dimensions.zone': {'dtype': 'str'}, 'mappings.snapshot.zone': {'dim': 'period'}}
            )
            with pytest.raises(
                sps.errors.SpecsolveError,
                match=re.escape("Mapping 'snapshot[zone]' is named after dimension 'zone', but its dim: is 'period'"),
            ):
                sps.check(spec)

        def test_a_by_typo_is_offered_the_mappings_it_could_have_meant(self) -> None:
            """A misspelt by= names the mappings on offer rather than only refusing."""
            spec = override(
                PERIODS,
                **{
                    'dimensions.bus': {'dtype': 'str'},
                    'mappings.snapshot.bus': {'dim': 'bus'},
                    'constraints.c': {'dims': ['bus'], 'expression': 'sum(x, over=snapshot, by=snapshot[bsu]) >= load'},
                },
            )
            with pytest.raises(
                sps.errors.SpecsolveError,
                match=re.escape("sum(by=snapshot[bsu]) names ['bsu'], which is no column of 'snapshot'"),
            ) as refused:
                sps.check(spec)
            assert "'bus'" in str(refused.value), f'the refusal offers the mapping on offer: {refused.value}'

    class TestTheAdviceCheckGivesOnADimension:
        def test_a_dimension_only_a_mapping_targets_draws_no_advice(self) -> None:
            """A mapping's target is reached, so check warns of nothing, and the suite raises on a warning."""
            sps.check(PERIODS)

        def test_check_advises_an_unused_dimension(self) -> None:
            """A dimension nothing spans and no mapping targets is advised against."""
            with pytest.warns(sps.errors.SpecsolveWarning, match="'scenario' is never used"):
                sps.check(override(PERIODS, **{'dimensions.scenario': {'dtype': 'str'}}))

        def test_a_dimension_grouped_into_draws_no_advice(self) -> None:
            """by= lands terms on its target, so the target is an axis with nothing declared over it and no warning fires."""
            sps.check(GROUPED_INTO_DRAWS)

    class TestWhatAMappingIsAndWhereItArrives:
        def test_a_mapping_arrives_under_its_own_key(self) -> None:
            """A mapping is data under its subject and its name, joined by a dot."""
            period = pl.DataFrame({'snapshot': [0, 1, 2], 'period': [1, 1, 2]})
            with sps.solve(PERIODS, periods_sources() | {'snapshot.period': period}) as result:
                assert result.objective == pytest.approx(6.0, rel=1e-9, abs=1e-9), 'each snapshot covers its load'

        def test_a_mapping_that_does_not_arrive_under_its_own_key_is_refused(self) -> None:
            """A mapping is data under its subject and its name, joined by a dot, so a build without it is refused."""
            with pytest.raises(sps.errors.DataError, match=re.escape("no data provided for mapping 'snapshot.period'")):
                sps.build(PERIODS, periods_sources()).close()

        def test_a_mapping_is_single_valued_per_label(self) -> None:
            """A key the mapping sends to two values is refused."""
            period = pl.DataFrame({'snapshot': [0, 0, 1, 2], 'period': [1, 2, 1, 2]})
            with pytest.raises(sps.errors.DataError, match='more than once'):
                sps.build(PERIODS, periods_sources() | {'snapshot.period': period}).close()

        def test_both_lanes_read_the_same_labels(self) -> None:
            """The linopy lane reads the snapshot[period] mapping as the relational lane does."""
            from tests.differential import differential

            period = pl.DataFrame({'snapshot': [0, 1, 2], 'period': [1, 1, 2]})
            with differential(PERIODS, periods_sources() | {'snapshot.period': period}) as run:
                assert run.result.objective == pytest.approx(6.0, rel=1e-9, abs=1e-9), 'each snapshot covers its load'

        def test_an_unused_target_still_checks_containment(self) -> None:
            """A mapping into a dimension no constraint groups by is checked all the same, on both lanes."""
            from tests.differential import both_lanes_refuse

            sources = unused_target_sources() | {'month': pl.DataFrame({'month': ['jan']})}
            both_lanes_refuse(UNUSED_TARGET, sources, re.escape("not 'month' labels"))

        def test_an_unused_target_without_labels_is_refused_with_the_true_reason(self) -> None:
            """The refusal names the missing labels, not data the caller may well have supplied (#488)."""
            from tests.differential import both_lanes_refuse

            message = both_lanes_refuse(
                UNUSED_TARGET, unused_target_sources(), re.escape("dimension 'month' has no labels")
            )
            assert "pass them under key 'month'" in message, f'the refusal says how to supply the labels: {message}'

        def test_a_mapping_is_not_a_column_of_the_labels_of_its_subject(self) -> None:
            """A labels table may carry stray columns, but one named after a mapping of it is a mapping somebody meant to supply."""
            generator = pl.DataFrame({'generator': ['g1', 'g2', 'g3'], 'bus': ['south', 'north', None]})
            with pytest.raises(
                sps.errors.DataError, match="the labels table of dimension 'generator' carries a 'bus' column"
            ):
                sps.solve(GENERATORS, generators_sources() | {'generator': generator}).close()

        def test_a_supplied_mapping_reaches_the_declared_mapping_without_touching_the_labels(self) -> None:
            """A generator in no row of the mapping is on no bus, and the labels go in as a bare list."""
            with sps.solve(GENERATORS, generators_sources()) as result:
                assert result.objective == pytest.approx(13.0, rel=1e-9, abs=1e-9), (
                    'north from g1 at 1, south from g2 at 2'
                )
                assert by_coordinate(result.primal('p')) == pytest.approx(
                    {('g1',): 5.0, ('g2',): 4.0, ('g3',): 0.0}, rel=1e-9, abs=1e-9
                ), 'g3, on no bus, serves nothing however cheap'

        def test_a_partial_mapping_is_supplied_as_the_rows_it_has(self) -> None:
            """Absence is the absent row, and a null in a mapping is refused as a null in a parameter is."""
            bus = pl.DataFrame({'generator': ['g1', 'g2', 'g3'], 'bus': ['north', 'south', None]})
            with pytest.raises(
                sps.errors.DataError, match=re.escape("mapping 'generator.bus' carries 1 row(s) with a null in 'bus'")
            ):
                sps.solve(GENERATORS, generators_sources() | {'generator.bus': bus}).close()

        @pytest.mark.parametrize(
            ('bus', 'says'),
            [
                pytest.param(
                    {'generator': ['g1'], 'generator.bus': ['north']},
                    "mapping 'generator.bus' must carry the columns ['generator', 'bus']",
                    id='named-after-its-source-not-its-mapping',
                ),
                pytest.param(
                    {'generator': ['g9'], 'bus': ['north']},
                    "mapping 'generator.bus' has value(s) in 'generator' that are not 'generator' labels: 'g9'",
                    id='key-is-not-a-label',
                ),
                pytest.param(
                    {'bus': ['north']},
                    "mapping 'generator.bus' must carry the columns ['generator', 'bus']",
                    id='no-key-column',
                ),
                pytest.param(
                    {'generator': ['g1', 'g1'], 'bus': ['north', 'south']},
                    "mapping 'generator.bus' holds 1 key(s) more than once: generator=g1",
                    id='mapped-twice',
                ),
            ],
        )
        def test_a_supplied_mapping_must_be_what_a_mapping_is(self, bus: dict, says: str) -> None:
            """A supplied mapping is single-valued, keyed by labels that exist, and spelled as its subject's key and its own name."""
            with pytest.raises(sps.errors.DataError, match=re.escape(says)):
                sps.solve(GENERATORS, generators_sources() | {'generator.bus': pl.DataFrame(bus)}).close()

        def test_a_supplied_mapping_agrees_with_the_oracle(self) -> None:
            """Both lanes read the mapping through tidy_sources, so both see it."""
            from tests.differential import differential

            with differential(GENERATORS, generators_sources()) as run:
                assert run.result.objective == pytest.approx(13.0, rel=1e-9, abs=1e-9), (
                    'north from g1 at 1, south from g2 at 2'
                )

        def test_a_supplied_mapping_is_refused_the_same_way_on_both_lanes(self) -> None:
            """The checks live in tidy_sources, which both lanes read data through, so one defect is one sentence."""
            from tests.differential import both_lanes_refuse

            bus = pl.DataFrame({'generator': ['g1', 'g1'], 'bus': ['north', 'south']})
            both_lanes_refuse(
                GENERATORS, generators_sources() | {'generator.bus': bus}, re.escape('holds 1 key(s) more than once')
            )

        def test_a_mapping_alone_does_not_say_which_labels_exist(self) -> None:
            """A mapping may omit labels and its order is whatever was typed, so it never supplies the labels of its subject."""
            bus = pl.DataFrame({'generator': ['g1', 'g2'], 'bus': ['north', 'south']})
            with pytest.raises(sps.errors.DataError, match=re.escape("dimension 'generator' has no labels")):
                sps.solve(GENERATORS, buses_and_costs() | {'generator.bus': bus}).close()

        def test_a_mapping_with_no_author_at_all_is_refused(self) -> None:
            """A mapping nothing supplies is missing data, not an empty mapping."""
            with pytest.raises(sps.errors.DataError, match=re.escape("no data provided for mapping 'generator.bus'")):
                sps.solve(GENERATORS, buses_and_costs() | {'generator': ['g1', 'g2', 'g3']}).close()

        def test_two_mappings_into_one_target_each_take_their_own_key(self) -> None:
            """Two mappings into one dimension are told apart by the key they arrive under."""
            with sps.solve(TWO_MAPS, two_maps_sources()) as result:
                assert result.objective == pytest.approx(3.0, rel=1e-9, abs=1e-9), 'each bus served by the line into it'

        def test_the_second_mapping_is_checked_as_hard_as_the_first(self) -> None:
            """The stray-column check runs per mapping and not per dimension."""
            line = pl.DataFrame({'line': ['l1', 'l2'], 'line_from': ['south', 'north']})
            with pytest.raises(sps.errors.DataError, match="carries a 'line_from' column"):
                sps.solve(TWO_MAPS, two_maps_sources() | {'line': line}).close()

        def test_a_supplied_mapping_does_not_reorder_the_labels_it_joins_onto(self) -> None:
            """A positional parameter is placed against the labels after the mapping is joined on, and the join may not move them."""
            sources = {
                't': pl.DataFrame({'t': [0, 1, 2]}),
                'g': ['n', 's'],
                't.g': pl.DataFrame({'t': [0, 1, 2], 'g': ['n', 'n', 's']}),
                'cost': [1.0, 10.0, 100.0],
                'cap': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 0.0, 0.0]}),
            }
            with sps.solve(GROUPED_PERIODS, sources) as result:
                assert result.objective == pytest.approx(1.0, rel=1e-9, abs=1e-9), 'the one unit at t=0 costs 1'

    class TestAWhereThatReadsAMapping:
        def test_a_where_reads_a_mapping_that_leaves_a_label_out(self) -> None:
            """A label the mapping has no row for satisfies no comparison over it, so nothing constrains snapshot 2."""
            spec = override(
                PERIODS,
                **{'mappings.snapshot.period.missing': 'absent', 'constraints.c.where': 'snapshot[period] == 1'},
            )
            sources = {
                'snapshot': [0, 1, 2],
                'period': pl.DataFrame({'period': [1, 2]}),
                'load': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [1.0, 2.0, 3.0]}),
                'snapshot.period': pl.DataFrame({'snapshot': [0, 1], 'period': [1, 1]}),
            }
            with sps.solve(spec, sources) as result:
                assert result.objective == pytest.approx(3.0, rel=1e-9, abs=1e-9), 'only snapshots 0 and 1 cover a load'
                assert by_coordinate(result.primal('x')) == pytest.approx(
                    {('0',): 1.0, ('1',): 2.0, ('2',): 0.0}, rel=1e-9, abs=1e-9
                ), 'no row reaches x at snapshot 2'

        @pytest.mark.parametrize(
            ('where', 'primal'),
            [
                pytest.param('line[kv] == 220', {'loop': 30.0, 'ring_a': 10.0}, id='a-mapping-into-an-int-dimension'),
                pytest.param(
                    'line[recv]',
                    {'loop': 30.0, 'ring_a': 10.0, 'ring_b': 20.0},
                    id='a-bare-mapping-is-the-partial-case',
                ),
                pytest.param(
                    "line[send] == 'north'",
                    {'loop': 30.0, 'ring_a': 10.0, 'spur': 40.0},
                    id='a-mapping-against-a-label',
                ),
                pytest.param(
                    'line[send] != line[recv]', {'ring_a': 10.0, 'ring_b': 20.0}, id='two-mappings-of-one-dimension'
                ),
                pytest.param('NOT line[kv] == 220', {'ring_b': 20.0, 'spur': 40.0}, id='negated'),
                pytest.param(
                    'line[kv] == 380 AND line[send] != line[recv]',
                    {'ring_b': 20.0},
                    id='conjoined-with-a-pair-comparison',
                ),
                pytest.param(
                    "at(bus == 'north', by=line[send])",
                    {'loop': 30.0, 'ring_a': 10.0, 'spur': 40.0},
                    id='a-condition-read-at',
                ),
                pytest.param(
                    "at(bus == 'north', by=line[recv])", {'loop': 30.0, 'ring_b': 20.0}, id='read-at-a-partial-mapping'
                ),
            ],
        )
        def test_a_where_reads_a_mapping(self, where: str, primal: dict[str, float]) -> None:
            """A where reads a mapping as a comparison, a bare name or at(), and a line the mapping leaves out satisfies none (#553)."""
            with sps.solve(override(NETWORK, **{'variables.f.where': where}), network_sources()) as result:
                assert by_coordinate(result.primal('f')) == pytest.approx(
                    {(line,): flow for line, flow in primal.items()}, rel=1e-9, abs=1e-9
                ), 'f is built at the lines the where admits, each at its cap'

        @pytest.mark.parametrize(
            ('where', 'objective'),
            [
                pytest.param('line[send] != line[recv]', 30.0, id='the-two-ring-lines-survive'),
                pytest.param("at(bus == 'north', by=line[recv]) AND line[kv] == 220", 30.0, id='read-at-conjoined'),
                pytest.param('NOT line[send] != line[recv]', 70.0, id='negated-over-a-partial-mapping'),
                pytest.param("line[recv] != 'north'", 10.0, id='not-equal-over-a-null-value'),
                pytest.param('line[recv] != line[send]', 30.0, id='not-equal-between-two-mappings'),
                pytest.param("at(bus == 'north', by=line[send])", 80.0, id='a-condition-read-at'),
                pytest.param("NOT at(bus == 'south', by=line[recv])", 90.0, id='negated-read-at-a-partial-mapping'),
            ],
        )
        def test_a_mapping_where_agrees_with_the_oracle(self, where: str, objective: float) -> None:
            """A wrong condition still solves, so the lanes must reach one objective on which rows survive, and the linopy lane has to exclude a null itself, as numpy answers None != 'north' with True (#553)."""
            from tests.differential import differential

            with differential(override(NETWORK, **{'variables.f.where': where}), network_sources()) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the caps of the lines the where admits'
                )

        def test_a_where_on_a_mapping_outside_the_entrys_dimensions_is_refused(self) -> None:
            """A mapping is read on the dimension it maps out of, which has to be one of the entry's."""
            ceiling = {
                'dims': ['bus'],
                'where': 'line[kv] == 220',
                'expression': 'sum(f, over=line, by=line[send]) <= 100',
            }
            with pytest.raises(
                sps.errors.SpecsolveError,
                match=re.escape("the dimension table of 'line' reads dims ['line'] outside the declared dims"),
            ):
                sps.check(override(NETWORK, **{'constraints.ceiling': ceiling}))

        def test_two_mappings_of_different_dims_cannot_be_compared(self) -> None:
            """No row carries both mappings, so the comparison has nothing to test."""
            spec = override(
                NETWORK,
                **{
                    'dimensions.zone': {'dtype': 'str'},
                    'mappings.bus.zone': {'dim': 'zone'},
                    'variables.f.where': 'line[send] != bus[zone]',
                },
            )
            with pytest.raises(sps.errors.SpecsolveError, match='over different dimensions'):
                sps.check(spec)

        def test_a_mapping_comparison_is_checked_against_its_dtype(self) -> None:
            """line[kv] is an int, so a quoted label on the right is refused rather than matching nothing (#460)."""
            with pytest.raises(sps.errors.SpecsolveError, match="has dtype 'int'"):
                sps.check(override(NETWORK, **{'variables.f.where': "line[kv] == 'high'"}))

        def test_a_mapping_compares_against_a_label_the_target_lacks(self) -> None:
            """A label no bus carries matches nothing and does not raise, so no f is built."""
            with sps.build(
                override(NETWORK, **{'variables.f.where': "line[send] == 'atlantis'"}), network_sources()
            ) as model:
                assert model.metrics().columns == 0

        @pytest.mark.parametrize(
            'patch',
            [
                pytest.param(
                    {'mappings.line.zone': {'dim': 'zone'}, 'variables.f.where': 'line[send] != line[zone]'},
                    id='two-targets-of-the-same-dtype',
                ),
                pytest.param({'variables.f.where': 'line[send] != line[kv]'}, id='two-targets-of-different-dtypes'),
            ],
        )
        def test_two_mappings_into_different_label_sets_cannot_be_compared(self, patch: dict) -> None:
            """One dimension is necessary but not sufficient, since a bus label is never a zone label."""
            with pytest.raises(sps.errors.SpecsolveError, match='over the same dimension'):
                sps.check(override(NETWORK, **{'dimensions.zone': {'dtype': 'str'}, **patch}))


class TestEdgeCases:
    class TestWhatAMappingIsAndWhereItArrives:
        @pytest.mark.parametrize(
            'month',
            [
                pytest.param(pl.DataFrame({'month': ['jan', 'feb']}), id='a-table'),
                pytest.param(['jan', 'feb'], id='a-bare-sequence'),
            ],
        )
        def test_a_mapping_may_target_a_dimension_nothing_spans_yet(self, month: object) -> None:
            """The first build after declaring a mapping, before a constraint groups into its target (#488)."""
            with sps.solve(UNUSED_TARGET, unused_target_sources() | {'month': month}) as result:
                assert result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'each period up to its cap of 5'
