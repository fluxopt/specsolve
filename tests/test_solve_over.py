"""solve_over: what a sweep refuses before it cuts a slice, the key a slice is read under, and what a carry hands on."""

from __future__ import annotations

import re

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from tests.helpers import by_coordinate, named_spec, sweep_shapes, with_dimension
from tests.models import (
    DISPATCH,
    DISPATCH_SPEC,
    MULTI_STORE,
    SCENARIO_DISPATCH,
    WINDOW,
    one_scenario,
    scenario_sources,
    span_sources,
)

#: A sweep over the scenarios of [`scenario_sources`][tests.models.scenario_sources], as plain data.
SCENARIOS = {'each': 'label', 'dim': 'scenario'}

#: Contiguous windows of four snapshots, as plain data.
WINDOWS = {'each': 'window', 'dim': 'snapshot', 'horizon': 4, 'lookahead': 0}

MYOPIC = named_spec('solve_over_myopic')

#: [`MYOPIC`][] over its periods, each building on the capacity `existing` gives it.
UNORDERED_PATHWAY = override(
    MYOPIC,
    [
        {
            'dimensions': {'period': {'dtype': 'int'}},
            'parameters': {'demand': {'dims': ['period']}},
            'variables': {'build': {'dims': ['generator', 'period']}, 'total': {'dims': ['generator', 'period']}},
            'constraints': {'accumulate': {'dims': ['generator', 'period']}, 'meet': {'dims': ['period']}},
            'objective': {'expression': 'sum(build * cost)'},
        }
    ],
)

#: [`UNORDERED_PATHWAY`][] with its periods in order, so one hands its capacity on to the next.
PATHWAY = override(UNORDERED_PATHWAY, [{'dimensions': {'period': {'ordered': True}}}])

#: Each period on its own, handed what the one before it built.
PERIODS = {'each': 'label', 'dim': 'period', 'carry': {'existing': 'total'}}

#: Dispatch with a size per generator, which is over no snapshot.
SIZED = override(
    DISPATCH_SPEC,
    [
        {
            'variables': {'size': {'dims': ['generator'], 'bounds': {'lower': 0}}},
            'constraints': {'within': {'dims': ['snapshot', 'generator'], 'expression': 'p <= size'}},
            'objective': {'expression': 'sum(p * cost) + sum(size)'},
        }
    ],
)

#: [`SIZED`][] over the scenarios, in which one size serves every scenario of a single solve.
SCENARIO_SIZED = override(with_dimension(SIZED, 'scenario', 'load'), [{'variables': {'size': {'dims': ['generator']}}}])

#: Buses that each get their need from every bus, `peer` being the alias of `bus`.
PEERS = named_spec('solve_over_alias')

#: [`PEERS`][]'s data. The zones come with a column named after the alias, which nothing declares.
PEER_SOURCES = {
    'bus': ['a', 'b', 'c'],
    'zone': ['n', 's'],
    'bus.zone': pl.DataFrame({'bus': ['a', 'b', 'c'], 'zone': ['n', 'n', 's'], 'peer': ['c', 'c', 'c']}),
    'need': {'a': 6.0, 'b': 9.0, 'c': 1.0},
    'cost': {'a': 1.0, 'b': 3.0, 'c': 2.0},
    'least': pl.DataFrame({'bus': ['b', 'c'], 'peer': ['c', 'b'], 'value': [0.5, 1.5]}),
    'room': {'n': 4.0, 's': 3.0},
    'link': pl.DataFrame({'peer': ['b', 'c', 'a', 'a'], 'bus': ['a', 'a', 'b', 'c']}),
}

#: [`PEERS`][] with no parameter over `peer`, so nothing in the data says which peers there are.
PEERS_WITHOUT_DATA = named_spec(
    'solve_over_alias',
    {
        'parameters': {'cost': None, 'least': None, 'room': None},
        'variables': {'sent': {'bounds': {'lower': 'need'}}},
        'constraints': {'within': None, 'floor': None, 'floor_added_up': None},
        'expressions': {'paid': None},
        'objective': {'expression': 'sum(sent)'},
    },
)

#: [`PEERS`][] where each bus has a hub, which is a bus too, and sends for the costs of the buses that it is the hub of.
HUBBED = override(
    PEERS,
    [
        {
            'mappings': {'bus': {'hub': {'dim': 'bus'}}},
            'constraints': {
                'hubbed': {
                    'dims': ['bus'],
                    'expression': 'sum(sent, over=peer) >= 2 * sum(cost, over=peer, by=peer[hub])',
                }
            },
        }
    ],
)

#: [`HUBBED`][]'s data, with `a` the hub of `b`, and `a` and `c` their own.
HUB_SOURCES = PEER_SOURCES | {'bus.hub': pl.DataFrame({'bus': ['a', 'b', 'c'], 'hub': ['a', 'a', 'c']})}

#: Capacity by year and vintage, `vintage` being the alias of `year`.
VINTAGES = named_spec('solve_over_vintages')

#: Units that are pairs of a plant and a period, each with a capacity of its own.
UNITS = named_spec('dimension_tables_units')

#: [`WINDOW`][tests.models.WINDOW] with a row that reads the load two snapshots ahead.
READS_AHEAD = override(
    WINDOW,
    [
        {
            'constraints': {
                'extra': {
                    'dims': ['snapshot'],
                    'expression': 'sum(p, over=generator) >= shift(load, along=snapshot, offset=-2, edge=0)',
                }
            }
        }
    ],
)

#: [`WINDOW`][tests.models.WINDOW] with a row that reads `p` as far along the snapshots as `delay` says.
DELAYED = override(
    WINDOW,
    [
        {
            'parameters': {'delay': {'dims': ['generator'], 'dtype': 'int'}},
            'constraints': {
                'extra': {
                    'dims': ['snapshot', 'generator'],
                    'expression': 'p >= shift(p, along=snapshot, offset=delay, edge=0) - 100',
                }
            },
        }
    ],
)

#: [`WINDOW`][tests.models.WINDOW] with a season per snapshot, read through a mapping.
SEASONED = override(
    WINDOW,
    [{'dimensions': {'season': {'dtype': 'str'}}, 'mappings': {'snapshot': {'season': {'dim': 'season'}}}}],
)


def _pathway() -> dict[str, object]:
    """[`PATHWAY`][]'s data: no capacity to start from, and a demand that grows over three periods."""
    return {
        'period': [1, 2, 3],
        'generator': pl.DataFrame({'generator': ['wind', 'gas']}),
        'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [1.0, 50.0]}),
        'existing': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [0.0, 0.0]}),
        'demand': pl.DataFrame({'period': [1, 2, 3], 'value': [10.0, 25.0, 40.0]}),
    }


def _solved_by_hand() -> list[sps.types.Result]:
    """Each period of [`_pathway`][] solved by [`MYOPIC`][] alone, its `existing` what the one before it ended with."""
    sources = {name: table for name, table in _pathway().items() if name != 'period'}
    solved = []
    for demand in (10.0, 25.0, 40.0):
        solved.append(sps.solve(MYOPIC, sources | {'demand': demand}))
        sources['existing'] = solved[-1].primal('total')
    return solved


def _unseeded() -> dict[str, object]:
    """Twelve snapshots of the window model's data, with no value for `soc_initial`."""
    sources = span_sources(12)
    del sources['soc_initial']
    return sources


def _refused_by(refused: pytest.ExceptionInfo, patterns: tuple[str, ...]) -> None:
    """*refused*'s message matches every one of *patterns*."""
    for pattern in patterns:
        assert re.search(pattern, str(refused.value)), f'the refusal does not match {pattern!r}: {refused.value}'


class TestContract:
    class TestWhatASweepTakesAsItsAxis:
        @pytest.mark.parametrize(
            ('over', 'dim', 'refusal'),
            [
                pytest.param(
                    SCENARIOS, 'scenario', r"EachLabel\('scenario'\).* it declares no 'scenario'", id='a-label'
                ),
                pytest.param(
                    SCENARIOS, 'snapshots', r"EachLabel\('snapshots'\).*Did you mean 'snapshot'", id='a-near-miss'
                ),
                pytest.param(
                    WINDOWS, 'snapshots', r"EachWindow\('snapshots', …\).*Did you mean 'snapshot'", id='a-window'
                ),
            ],
        )
        def test_a_dimension_the_spec_does_not_declare_is_refused_with_what_would_declare_it(
            self, over: dict, dim: str, refusal: str
        ) -> None:
            """Both axes cut what a single solve is over, so a column of the data alone is no axis."""
            with pytest.raises(sps.errors.SpecsolveError, match=refusal) as refused:
                sps.solve_over(DISPATCH_SPEC, DISPATCH.sources, {**over, 'dim': dim})
            assert 'declare it under dimensions:' in str(refused.value), 'the refusal names the rewrite'

        @pytest.mark.parametrize('over', [pytest.param(SCENARIOS, id='a-label'), pytest.param(WINDOWS, id='a-window')])
        def test_a_dimension_with_no_labels_of_its_own_is_refused_with_the_one_that_has_them(self, over: dict) -> None:
            """A dimension with members is cut along a member, and an alias has the labels of the dimension it repeats."""
            with pytest.raises(sps.errors.SpecsolveError, match=r"Cut one of the members instead: 'period', 'plant'"):
                sps.solve_over(UNITS, {}, {**over, 'dim': 'unit'})
            aliased = override(
                DISPATCH_SPEC,
                [
                    {
                        'dimensions': {'other': {'alias': 'generator'}},
                        'parameters': {'swap': {'dims': ['generator', 'other'], 'missing': 0}},
                    }
                ],
            )
            with pytest.raises(
                sps.errors.SpecsolveError,
                match=r"cannot cut 'other', which is an alias of 'generator' .* Cut 'generator' instead",
            ):
                sps.solve_over(aliased, DISPATCH.sources, {**over, 'dim': 'other'})

        @pytest.mark.parametrize(
            'over',
            [
                pytest.param({'each': 'label', 'dim': 'bus'}, id='a-label'),
                pytest.param({'each': 'window', 'dim': 'bus', 'horizon': 2, 'lookahead': 0}, id='a-window'),
            ],
        )
        @pytest.mark.parametrize('shape', sweep_shapes())
        def test_an_alias_of_the_dimension_keeps_every_label(self, shape, over: dict, tmp_path) -> None:
            """A slice cut its alias with the dimension, so each row between two labels was in no slice (#2557)."""
            whole = sps.solve(PEERS, PEER_SOURCES)
            sweep = shape(tmp_path, PEERS, PEER_SOURCES, over)
            assert sweep.records['objective'].sum() == pytest.approx(whole.objective), 'nothing ties two buses together'
            assert by_coordinate(sweep.primal('sent')) == pytest.approx(by_coordinate(whole.primal('sent'))), (
                'every bus has a row for each of its three peers'
            )
            assert by_coordinate(sweep.evaluate('paid')) == pytest.approx(by_coordinate(whole.evaluate('paid'))), (
                'and pays each of them'
            )
            assert sweep.spec == PEERS, 'the sweep has the spec it was given, in which peer is an alias'

        def test_an_alias_no_parameter_is_over_keeps_every_label(self) -> None:
            """Without data over the alias nothing refused the slices, and their answers were short of rows (#2557)."""
            sources = {name: PEER_SOURCES[name] for name in ('bus', 'zone', 'bus.zone', 'link', 'need')}
            sweep = sps.solve_over(PEERS_WITHOUT_DATA, sources, {'each': 'label', 'dim': 'bus'})
            assert sweep.records['objective'].to_list() == [18.0, 27.0, 3.0], 'each bus sends its need to three peers'

        @pytest.mark.parametrize(
            ('given', 'refusal'),
            [
                pytest.param(
                    {'bus.zone': pl.DataFrame({'bus': ['a', 'b'], 'zone': ['n', 'n']})},
                    "'bus.zone' has no row at bus=c",
                    id='a-label',
                ),
                pytest.param(
                    {'bus.zone': pl.DataFrame({'node': ['a'], 'zone': ['n']})},
                    "'bus.zone' must carry the columns",
                    id='its-key',
                ),
                pytest.param(
                    {'bus.hub': pl.DataFrame({'bus': ['a', 'b', 'c'], 'node': ['a', 'a', 'c']})},
                    "'bus.hub' must carry the columns",
                    id='its-label-of-the-dimension',
                ),
            ],
        )
        def test_a_mapping_the_alias_reads_is_refused_by_the_name_it_was_given_under(self, given, refusal) -> None:
            """Every slice reads the mappings of every peer, and its own name for them is no source of the caller's (#2557)."""
            with pytest.raises(sps.errors.DataError, match=refusal):
                sps.solve_over(HUBBED, HUB_SOURCES | given, {'each': 'label', 'dim': 'bus'})

        def test_a_mapping_the_alias_reads_leaves_out_the_labels_the_spec_lets_it(self) -> None:
            """A bus in no zone is one that no room limits, in a slice as in one solve (#2557)."""
            spec = override(PEERS, [{'mappings': {'bus': {'zone': {'missing': 'absent'}}}}])
            sources = PEER_SOURCES | {'bus.zone': pl.DataFrame({'bus': ['b', 'c'], 'zone': ['n', 's']})}
            sweep = sps.solve_over(spec, sources, {'each': 'label', 'dim': 'bus'})
            assert by_coordinate(sweep.primal('sent')) == pytest.approx(
                by_coordinate(sps.solve(spec, sources).primal('sent'))
            ), 'the rows of each bus are those of one solve'

        def test_a_mapping_onto_the_dimension_itself_is_cut_with_it(self) -> None:
            """The hub of a bus is a bus, and a slice was refused for each peer with its hub in another slice (#2558)."""
            sweep = sps.solve_over(HUBBED, HUB_SOURCES, {'each': 'window', 'dim': 'bus', 'horizon': 2, 'lookahead': 0})
            sent = dict(sweep.primal('sent').group_by('bus').agg(pl.col('value').sum()).iter_rows())
            assert sent == pytest.approx({'a': 8.0, 'b': 8.0, 'c': 4.0}), (
                'twice the costs at a and b, and twice that at c'
            )
            assert by_coordinate(sweep.primal('sent')) == pytest.approx(
                by_coordinate(sps.solve(HUBBED, HUB_SOURCES).primal('sent'))
            ), 'the rows of each bus are those of one solve'

        def test_a_slice_built_alone_has_every_label_of_the_alias(self, tmp_path) -> None:
            """The model of one bus is a model like any other, so it solves again from its own archive (#2557)."""
            with sps.build_slice(PEERS, PEER_SOURCES, {'each': 'label', 'dim': 'bus'}, 'b') as model:
                alone = model.solve(archive=tmp_path / 'b')
            assert alone.primal('sent')['peer'].to_list() == ['a', 'b', 'c'], 'one row per peer of the one bus'
            held = sps.read_archive(tmp_path / 'b')
            again = sps.solve(held.spec, held.sources)
            assert again.objective == pytest.approx(alone.objective), 'the archive holds the labels of the alias'

        def test_an_expression_off_the_archive_reads_every_label_of_the_alias(self, tmp_path) -> None:
            """Each slice is built again to value an expression, from the same labels it was solved with (#2557)."""
            sps.solve_over(PEERS, PEER_SOURCES, {'each': 'label', 'dim': 'bus'}, archive=tmp_path / 'run')
            costs = sps.read_archive(tmp_path / 'run').evaluate('sum(cost, over=peer)')
            assert dict(costs.iter_rows()) == {'a': 6.0, 'b': 6.0, 'c': 6.0}, 'each bus adds up all three costs'

        @pytest.mark.parametrize(
            ('over', 'got'),
            [
                pytest.param([['low', {}], ['high', {}]], '(got list)', id='a-list-of-pairs'),
                pytest.param('scenario', '(got str)', id='the-name-of-a-dimension'),
            ],
        )
        def test_an_over_that_is_no_axis_is_refused_before_anything_is_read(self, over: object, got: str) -> None:
            """Anything but an axis is refused by its type rather than at the first attribute an axis has."""
            with pytest.raises(sps.errors.SpecsolveError, match='over= takes EachLabel or EachWindow') as refused:
                sps.solve_over(DISPATCH_SPEC, scenario_sources(), over)
            assert got in str(refused.value), 'the refusal names the type it was given'

        @pytest.mark.parametrize(
            ('over', 'refusal'),
            [
                pytest.param(
                    {'dim': 'snapshot'}, re.escape("under 'each', one of ['label', 'window'] (got None)"), id='no-each'
                ),
                pytest.param(
                    {'each': 'slice', 'dim': 'snapshot'}, re.escape("(got 'slice')"), id='an-each-that-names-no-axis'
                ),
                pytest.param(
                    {'each': 'label', 'dim': 'period', 'carries': {}},
                    r"takes 'each' and \['dim', 'carry'\].*\['carries'\] is not one of them",
                    id='a-key-the-axis-does-not-take',
                ),
                pytest.param(
                    {'each': 'window', 'dim': 'snapshot', 'horizon': 4},
                    re.escape("['dim', 'horizon', 'lookahead'] are required: ['lookahead'] is missing"),
                    id='a-key-the-axis-needs',
                ),
            ],
        )
        def test_an_axis_dict_that_names_no_axis_is_refused_with_the_keys_it_takes(
            self, over: dict, refusal: str
        ) -> None:
            """An axis given as plain data names its kind and its keys, and the refusal lists the ones it takes."""
            with pytest.raises(sps.errors.SpecsolveError, match=refusal):
                sps.solve_over(WINDOW, span_sources(12), over)

        def test_a_window_over_a_dimension_not_declared_ordered_is_refused(self) -> None:
            """A window is a run of consecutive labels, and only an ordered dimension says which labels are consecutive."""
            spec = named_spec('solve_over_unordered')
            with pytest.raises(
                sps.errors.SpecsolveError,
                match=re.escape("EachWindow('snapshot') reads the order of 'snapshot', which is not declared ordered"),
            ) as refused:
                sps.solve_over(spec, DISPATCH.sources, {**WINDOWS, 'horizon': 2})
            assert "'snapshot: {ordered: true}'" in str(refused.value), 'the refusal names the rewrite'
            assert 'EachLabel solves each label on its own' in str(refused.value), 'and the axis that needs no order'

    class TestEachLabel:
        @pytest.mark.parametrize('shape', sweep_shapes())
        def test_each_slice_is_the_answer_of_a_spec_without_the_dimension(self, shape, tmp_path) -> None:
            """Each label is solved on its own, so an entry over the dimension and one that is not are both keyed by it, once."""
            sweep = shape(tmp_path, SCENARIO_SIZED, scenario_sources(), SCENARIOS)
            assert sweep.keys == ['low', 'mid', 'high'], 'the slices run in the order of the labels in the sources'
            for key, objective in sweep.records.select('scenario', 'objective').iter_rows():
                alone = sps.solve(SIZED, one_scenario(key))
                assert objective == pytest.approx(alone.objective), f'{key} has the objective of its own model'
                for name in ('p', 'size'):
                    answer = sweep.primal(name)
                    assert answer.columns == ['scenario', *alone.primal(name).columns], 'the key first, and once'
                    at_key = answer.filter(pl.col('scenario') == key).drop('scenario')
                    assert by_coordinate(at_key) == pytest.approx(by_coordinate(alone.primal(name))), (
                        f'{name} is what the scenario alone gives, a size of its own included'
                    )

        def test_a_member_of_a_dimension_is_cut_with_the_labels_that_hold_it(self) -> None:
            """Cutting `plant` cuts the units it is a member of, so each plant is solved over its own."""
            sources = {
                'period': [1, 2],
                'plant': ['a', 'b'],
                'unit': pl.DataFrame({'plant': ['a', 'a', 'b'], 'period': [1, 2, 1]}),
                'cap': pl.DataFrame({'plant': ['a', 'a', 'b'], 'period': [1, 2, 1], 'value': [1.0, 2.0, 4.0]}),
            }
            sweep = sps.solve_over(UNITS, sources, {'each': 'label', 'dim': 'plant'})
            assert dict(sweep.records.select('plant', 'objective').iter_rows()) == {'a': 3.0, 'b': 4.0}, (
                'a has two units, of 1 and 2, and b has one of 4'
            )

        def test_one_spec_solves_the_labels_together_or_each_on_its_own(self) -> None:
            """Nothing ties the scenarios together, so their objectives add up to the one of a single solve."""
            alone = sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), SCENARIOS)
            together = sps.solve(SCENARIO_DISPATCH, scenario_sources())
            assert alone.records['objective'].sum() == pytest.approx(together.objective), 'the same total either way'

        @pytest.mark.parametrize('shape', sweep_shapes('read', 'scanned', 'archived'))
        def test_an_expression_off_the_archive_is_valued_at_each_label(self, shape, tmp_path) -> None:
            """A sum over every dimension is one number per slice, where a window has no answer to give for it."""
            sweep = shape(tmp_path, SCENARIO_DISPATCH, scenario_sources(), SCENARIOS)
            assert dict(sweep.evaluate('sum(p * cost)').iter_rows()) == pytest.approx(
                dict(sweep.records.select('scenario', 'objective').iter_rows())
            ), 'the cost of a slice is its objective'
            assert sweep.evaluate('p * cost').columns == ['scenario', 'generator', 'snapshot', 'value'], 'the key once'

        def test_a_label_that_has_no_solution_leaves_the_others_solved(self) -> None:
            """One scenario asks for more than the generators give, and its record says so beside the answers of the rest."""
            sources = scenario_sources()
            load = sources['load'].with_columns(
                value=pl.when(pl.col('scenario') == 'mid').then(1e6).otherwise(pl.col('value'))
            )
            sweep = sps.solve_over(SCENARIO_DISPATCH, sources | {'load': load}, SCENARIOS)
            assert sweep.records['termination_condition'].to_list() == ['optimal', 'infeasible', 'optimal'], (
                'one record per scenario, in slice order'
            )
            assert sweep.primal('p')['scenario'].unique().sort().to_list() == ['high', 'low'], 'mid has no rows'

        def test_a_carry_drops_the_dimension_and_hands_on_the_row_of_the_label(self, tmp_path) -> None:
            """The capacity one period ends with seeds the next, live, on a resume that reads it back, and for a slice built alone."""
            sources = _pathway()
            objectives = [period.objective for period in _solved_by_hand()]
            assert objectives == pytest.approx([10.0, 15.0, 15.0]), 'wind builds the increment of each period'
            sweep = sps.solve_over(PATHWAY, sources, PERIODS, archive=tmp_path / 'run')
            assert sweep.records['objective'].to_list() == pytest.approx(objectives), (
                'each period builds on what the one before it ended with'
            )
            (tmp_path / 'run' / 'answer' / 'record' / '000002.parquet').unlink()
            resumed = sps.solve_over(PATHWAY, sources, PERIODS, archive=tmp_path / 'run')
            assert resumed.records['objective'].to_list() == pytest.approx(objectives), (
                'the last period starts from the one read back'
            )
            for held in (sweep, sps.read_archive(tmp_path / 'run')):
                with sps.build_slice(PATHWAY, sources, PERIODS, 3, sweep=held) as model:
                    assert model.solve().objective == pytest.approx(objectives[2]), (
                        'the slice is built from the period before it'
                    )

        def test_a_carry_hands_on_a_parameter_over_the_alias(self) -> None:
            """Each year keeps what the years before it built, a row per vintage, and builds the rest (#2557)."""
            years = [2030, 2040, 2050]
            sources = {
                'year': years,
                'load': dict(zip(years, [10.0, 15.0, 30.0], strict=True)),
                'standing': pl.DataFrame({'vintage': years, 'value': [0.0, 0.0, 0.0]}),
                'built': pl.DataFrame({'year': years, 'vintage': years, 'value': [1.0, 1.0, 1.0]}),
            }
            sweep = sps.solve_over(VINTAGES, sources, {'each': 'label', 'dim': 'year', 'carry': {'standing': 'cap'}})
            assert sweep.primal('cap').filter(pl.col('value') > 0).rows() == [
                (2030, 2030, 10.0),
                (2040, 2030, 10.0),
                (2040, 2040, 5.0),
                (2050, 2030, 10.0),
                (2050, 2040, 5.0),
                (2050, 2050, 15.0),
            ], 'a vintage stands from the year it was built on'

        @pytest.mark.parametrize('given', [None, 'its-own-sweep', 'one-solve'])
        def test_a_start_reaches_each_label(self, given: str | None) -> None:
            """An earlier answer is cut to each label as a source is, whether it is keyed by the label or lacks it."""
            sources = scenario_sources()
            earlier = sps.solve_over(SCENARIO_SIZED, sources, SCENARIOS)
            start = {None: None, 'its-own-sweep': earlier, 'one-solve': sps.solve(SCENARIO_SIZED, sources)}[given]
            again = sps.solve_over(SCENARIO_SIZED, sources, SCENARIOS, start=start)
            assert by_coordinate(again.primal('p')) == pytest.approx(by_coordinate(earlier.primal('p'))), (
                'a start changes the time and never the optimum'
            )

        @pytest.mark.parametrize(
            ('spec', 'over', 'refusal'),
            [
                pytest.param(
                    override(PATHWAY, [{'constraints': {'cap': {'dims': [], 'expression': 'sum(build) <= 100'}}}]),
                    {},
                    r"(?s)EachLabel\('period'\) cuts 'period', which the model ties together.*'cap': sums over period",
                    id='a-sum-over-the-labels',
                ),
                pytest.param(
                    override(
                        PATHWAY,
                        [
                            {
                                'constraints': {
                                    'ramp': {
                                        'dims': ['period', 'generator'],
                                        'expression': 'total <= shift(total, along=period, offset=-1, edge=0) + 100',
                                    }
                                },
                            }
                        ],
                    ),
                    {},
                    r"reads 1 label\(s\) ahead.*EachWindow\('period', horizon=1, lookahead=1\)",
                    id='a-row-that-reads-the-next-label',
                ),
                pytest.param(
                    UNORDERED_PATHWAY,
                    {'carry': {'existing': 'total'}},
                    r"'period' is not declared ordered.*Declare 'period: \{ordered: true\}'",
                    id='a-carry-along-labels-in-no-order',
                ),
                pytest.param(
                    override(PATHWAY, [{'parameters': {'existing': {'dims': ['generator', 'period']}}}]),
                    {'carry': {'existing': 'total'}},
                    "carry 'existing' <- 'total' keeps 'period', the dimension the sweep cuts",
                    id='a-carry-that-keeps-the-dimension',
                ),
            ],
        )
        def test_what_no_label_can_be_solved_alone_for_is_refused(self, spec, over: dict, refusal: str) -> None:
            """What the model ties together, reads ahead or hands on in no order is refused before a slice is taken."""
            with pytest.raises(sps.errors.SpecsolveError, match=refusal):
                sps.solve_over(spec, _pathway(), {'each': 'label', 'dim': 'period', **over})

    class TestTheKeyASliceIsReadUnder:
        @pytest.mark.parametrize('key_name', ['value', 'status', 'termination_condition', 'objective'], ids=str)
        def test_a_key_that_collides_with_a_fixed_column_is_refused(self, key_name: str) -> None:
            """A key named like a column every table or the record carries would replace that column rather than join it."""
            with pytest.raises(sps.errors.SpecsolveError, match=rf"key_name='{key_name}' .* column"):
                sps.solve_over(WINDOW, span_sources(8), {**WINDOWS, 'key_name': key_name})

        @pytest.mark.parametrize(
            'key_name', ['columns', 'rows', 'solves', 'solver_instances', 'build_seconds'], ids=str
        )
        def test_a_key_named_like_a_metrics_column_is_refused_before_a_slice_is_solved(self, key_name: str) -> None:
            """The metrics of a sweep carry the key beside every metric, so a key named like one is refused before a slice is solved."""
            with pytest.raises(sps.errors.SpecsolveError, match=rf"key_name='{key_name}' .* column"):
                sps.solve_over(WINDOW, span_sources(8), {**WINDOWS, 'key_name': key_name})

        @pytest.mark.parametrize('dim', ['objective', 'solves'], ids=str)
        def test_a_dimension_named_like_a_column_of_the_record_cannot_be_cut_by_label(self, dim: str) -> None:
            """The dimension is the key of a label sweep, and the record or the metrics would hold it twice."""
            spec = with_dimension(DISPATCH_SPEC, dim, 'load')
            with pytest.raises(sps.errors.SpecsolveError, match=rf"EachLabel\('{dim}'\) .* column"):
                sps.solve_over(spec, {}, {'each': 'label', 'dim': dim})

    class TestWhatASweepRefusesInItsData:
        def test_a_load_with_no_scenario_is_refused_as_for_a_single_solve(self) -> None:
            """A null label belongs to no slice, and a slice that dropped the row would answer another question."""
            load = scenario_sources()['load'].with_columns(
                scenario=pl.when(pl.col('scenario') != 'mid').then(pl.col('scenario'))
            )
            with pytest.raises(
                sps.errors.DataError, match=re.escape("value(s) in 'scenario' that are not 'scenario' labels: None")
            ):
                sps.solve_over(SCENARIO_DISPATCH, scenario_sources() | {'load': load}, SCENARIOS)

        @pytest.mark.parametrize('form', ['alone', 'windowed'])
        def test_a_window_refuses_labels_that_carry_a_mapping_as_a_single_solve_does(self, form: str) -> None:
            """A labels table that carries a mapping's column is refused for one solve and for a window alike."""
            seasons = ['winter'] * 4 + ['summer'] * 4
            sources = span_sources(8) | {
                'season': ['winter', 'summer'],
                'snapshot.season': pl.DataFrame({'snapshot': range(8), 'season': seasons}),
                'snapshot': pl.DataFrame({'snapshot': range(8), 'season': seasons}),
            }
            call = {
                'alone': lambda: sps.solve(SEASONED, sources),
                'windowed': lambda: sps.solve_over(SEASONED, sources, WINDOWS),
            }[form]
            with pytest.raises(
                sps.errors.DataError, match="the labels table of dimension 'snapshot' carries a 'season' column"
            ):
                call()

        def test_a_label_the_dimension_does_not_have_is_refused_under_windows_as_for_a_single_solve(self) -> None:
            """A row at a label the dimension lacks falls in no window, so every window keeps it and the build refuses it."""
            load = pl.DataFrame(
                {
                    'snapshot': [0, 1, 2, 3, 4, 5, 6, 7, 99],
                    'value': [5.0, 9.0, 30.0, 40.0, 6.0, 8.0, 35.0, 45.0, 1.0],
                }
            )
            with pytest.raises(
                sps.errors.DataError, match=re.escape("value(s) in 'snapshot' that are not 'snapshot' labels")
            ):
                sps.solve_over(WINDOW, span_sources(8) | {'load': load}, WINDOWS)

        def test_a_window_needs_the_labels_a_single_solve_needs(self) -> None:
            """The labels a window cuts are the dimension's own, so a sweep with no labels for it is refused."""
            sources = span_sources(8)
            del sources['snapshot']
            with pytest.raises(sps.errors.DataError, match="dimension 'snapshot' has no labels"):
                sps.solve_over(WINDOW, sources, WINDOWS)

        def test_a_horizon_list_that_stops_short_of_the_axis_is_refused(self) -> None:
            """The labels past the last horizon would be solved by no window, and the stitch would read as a whole schedule."""
            with pytest.raises(sps.errors.DataError, match=r'keeps 7 label\(s\) across 2 window\(s\).*has 12'):
                sps.solve_over(WINDOW, span_sources(12), {**WINDOWS, 'horizon': [3, 4]})

    class TestHowFarAWindowReads:
        def test_a_budget_over_the_whole_windowed_dimension_is_refused_with_the_change_that_would_lift_it(
            self,
        ) -> None:
            """A sum over every snapshot couples every window, and the refusal names the rolling form that windows."""
            spec = override(
                WINDOW, [{'constraints': {'extra': {'dims': [], 'expression': 'sum(discharge, over=snapshot) <= 100'}}}]
            )
            with pytest.raises(sps.errors.SpecsolveError, match="constraint 'extra': sums over snapshot") as refused:
                sps.solve_over(spec, span_sources(8), WINDOWS)
            assert 'sum_back(window=n)' in str(refused.value), 'the refusal names the rolling form'

        @pytest.mark.parametrize(
            ('lookahead', 'refused'),
            [
                pytest.param(0, 'looks ahead by 0 label(s), and the model reads 2 ahead', id='refused'),
                pytest.param(2, None, id='covered'),
            ],
        )
        def test_a_window_must_look_ahead_as_far_as_the_rows_read(self, lookahead: int, refused: str | None) -> None:
            """A shift by -2 reads two rows ahead, so a contiguous window would read past its end and a lookahead of two covers it."""
            axis = {**WINDOWS, 'lookahead': lookahead}
            if refused is None:
                assert sps.solve_over(READS_AHEAD, span_sources(8), axis).keys == [0, 4], 'one key per window start'
                return
            with pytest.raises(sps.errors.SpecsolveError, match=re.escape(refused)):
                sps.solve_over(READS_AHEAD, span_sources(8), axis)

        @pytest.mark.parametrize(
            ('delay', 'lookahead', 'refused'),
            [
                pytest.param([1, 2], 0, None, id='a-delay-behind-needs-no-overlap'),
                pytest.param([-1, -3], 0, 'the model reads 3 ahead', id='a-delay-ahead-needs-the-overlap'),
                pytest.param([-1, -3], 3, None, id='and-an-overlap-of-three-covers-it'),
            ],
        )
        def test_an_offset_the_data_decides_is_read_off_the_data(
            self, delay: list[int], lookahead: int, refused: str | None
        ) -> None:
            """An offset that names a parameter reaches as far as its values say, and their sign says which way."""
            sources = span_sources(8) | {'delay': pl.DataFrame({'generator': ['wind', 'gas'], 'value': delay})}
            axis = {**WINDOWS, 'lookahead': lookahead}
            if refused is None:
                assert sps.solve_over(DELAYED, sources, axis).keys == [0, 4], 'one key per window start'
                return
            with pytest.raises(sps.errors.SpecsolveError, match=refused):
                sps.solve_over(DELAYED, sources, axis)

    class TestWhatACarryHandsOn:
        @pytest.mark.parametrize(
            ('spec', 'sources', 'over', 'patterns'),
            [
                pytest.param(
                    WINDOW,
                    span_sources(12),
                    {**WINDOWS, 'carry': {'soc_initial': 'p'}},
                    (r'would collapse .*at once', re.escape("['generator', 'snapshot']")),
                    id='collapses-two-dimensions',
                ),
                pytest.param(
                    WINDOW,
                    span_sources(12),
                    {**WINDOWS, 'carry': {'p_max': 'soc'}},
                    ('cannot line up',),
                    id='parameter-over-more-than-the-variable',
                ),
                pytest.param(
                    WINDOW,
                    span_sources(12),
                    {**WINDOWS, 'carry': {'load': 'soc'}},
                    (re.escape("carry 'load' <- 'soc' keeps 'snapshot'"), 'no two slices hold the same labels'),
                    id='a-window-carrying-a-whole-table-over-the-dimension-it-windows',
                ),
                pytest.param(
                    override(PATHWAY, [{'parameters': {'floor': {'dims': []}}}]),
                    {},
                    {**PERIODS, 'carry': {'floor': 'total'}},
                    ('would collapse .*at once', re.escape("['generator', 'period']")),
                    id='a-label-sweep-collapsing-a-dimension-beside-its-own',
                ),
                pytest.param(
                    override(
                        MULTI_STORE,
                        [
                            {
                                'parameters': {'budget': {'dims': []}},
                                'variables': {'built': {'dims': ['storage'], 'bounds': {'lower': 0, 'upper': 100}}},
                            }
                        ],
                    ),
                    span_sources(12)
                    | {
                        'storage': pl.DataFrame({'storage': ['battery', 'pumped']}),
                        'soc_initial': pl.DataFrame({'storage': ['battery', 'pumped'], 'value': [40.0, 20.0]}),
                        'efficiency': pl.DataFrame({'storage': ['battery', 'pumped'], 'value': [0.9, 0.75]}),
                        'budget': pl.DataFrame({'value': [1.0]}),
                    },
                    {**WINDOWS, 'carry': {'budget': 'built'}},
                    ("collapses 'storage', and this axis advances along 'snapshot'", 'Reduce'),
                    id='a-window-collapsing-a-dimension-that-is-not-its-own',
                ),
            ],
        )
        def test_a_carry_that_cannot_line_up_says_so_before_anything_solves(
            self, spec: dict, sources: dict, over: dict, patterns: tuple[str, ...]
        ) -> None:
            """Whether a carry lines up is answerable from its two entries and the axis, which advances along one dimension."""
            with pytest.raises(sps.errors.SpecsolveError) as refused:
                sps.solve_over(spec, sources, over)
            _refused_by(refused, patterns)

        def test_a_slice_that_leaves_nothing_to_carry_stops_the_sweep_by_name(self) -> None:
            """An infeasible window under a carry leaves the next nothing to start from, and the refusal names both slices."""
            load = pl.DataFrame(
                {
                    'snapshot': range(12),
                    'value': [5.0, 9.0, 30.0, 40.0, 6.0, 10000.0, 35.0, 45.0, 7.0, 10.0, 25.0, 50.0],
                }
            )
            with pytest.raises(sps.errors.SpecsolveError, match=r'slice 4 .*infeasible') as refused:
                sps.solve_over(WINDOW, span_sources(12) | {'load': load}, {**WINDOWS, 'carry': {'soc_initial': 'soc'}})
            assert 'slice 8' in str(refused.value), 'the refusal names the slice that had nothing to start from'

        def test_a_carry_with_no_seed_says_the_first_slice_needs_one(self) -> None:
            """A carry writes its parameter from the second slice on, so the first needs a value and the refusal says so."""
            with pytest.raises(sps.errors.SpecsolveError, match="carry writes 'soc_initial' from the second slice on"):
                sps.solve_over(WINDOW, _unseeded(), {**WINDOWS, 'carry': {'soc_initial': 'soc'}})

        def test_a_myopic_pathway_carries_a_whole_vector(self) -> None:
            """A carry between two entries over the same dimension drops nothing, so each period builds only the increment."""
            runs = sps.solve_over(PATHWAY, _pathway(), PERIODS)
            assert runs.keys == [1, 2, 3], 'one key per period'
            assert by_coordinate(runs.primal('build')) == pytest.approx(
                {
                    ('wind', '1'): 10.0,
                    ('wind', '2'): 15.0,
                    ('wind', '3'): 15.0,
                    ('gas', '1'): 0.0,
                    ('gas', '2'): 0.0,
                    ('gas', '3'): 0.0,
                },
                rel=1e-9,
                abs=1e-9,
            ), 'wind builds the increment of each period'
            assert by_coordinate(runs.primal('total')) == pytest.approx(
                {
                    ('wind', '1'): 10.0,
                    ('wind', '2'): 25.0,
                    ('wind', '3'): 40.0,
                    ('gas', '1'): 0.0,
                    ('gas', '2'): 0.0,
                    ('gas', '3'): 0.0,
                },
                rel=1e-9,
                abs=1e-9,
            ), 'and carries the whole of what it built'


class TestRefusals:
    class TestTheKeyASliceIsReadUnder:
        @pytest.mark.parametrize('key_name', ['specsolve_case', 'Specsolve_case', 'SPECSOLVE_CASE'], ids=str)
        def test_a_slice_key_with_the_reserved_prefix_is_refused_in_any_letter_case(self, key_name: str) -> None:
            """A query engine reads Specsolve_x as specsolve_x, so the reserved prefix is refused in any letter case."""
            with pytest.raises(
                sps.errors.SpecsolveError, match=re.escape(f"key_name='{key_name}' starts with 'specsolve_'")
            ):
                sps.solve_over(WINDOW, span_sources(8), {**WINDOWS, 'key_name': key_name})

        @pytest.mark.parametrize(
            ('spec', 'sources', 'over', 'refusal', 'unsaid'),
            [
                pytest.param(
                    WINDOW,
                    span_sources(12),
                    {**WINDOWS, 'horizon': [3, 4], 'key_name': 'generator'},
                    re.escape("key_name='generator' is a dimension the spec declares"),
                    'horizon keeps',
                    id='a-dimension-of-the-spec',
                ),
                pytest.param(
                    WINDOW,
                    span_sources(12),
                    {**WINDOWS, 'horizon': [3, 4], 'key_name': 'value'},
                    r"key_name='value' .* column",
                    'horizon keeps',
                    id='a-column-of-every-table',
                ),
            ],
        )
        def test_a_taken_key_name_is_refused_before_the_sources_are_sliced(
            self, spec: dict, sources: dict, over: dict, refusal: str, unsaid: str
        ) -> None:
            """The key name is refused before the axis reads a source, so a source it would refuse does not hide it (#2369)."""
            with pytest.raises(sps.errors.SpecsolveError, match=refusal) as refused:
                sps.solve_over(spec, sources, over)
            assert unsaid not in str(refused.value), f'the refusal says {unsaid!r}, which it must not'

    class TestWhatASweepRefusesInItsData:
        def test_a_window_cuts_its_tables_before_it_refuses_a_horizon_list_that_stops_short(self) -> None:
            """A parameter the windows cannot cut is refused ahead of a horizon list that stops short (#2369)."""
            spec = override(WINDOW, [{'parameters': {'price': {'dims': ['snapshot', 'generator']}}}])
            with pytest.raises(
                sps.errors.DataError, match="parameter 'price': a sequence runs along one dimension"
            ) as refused:
                sps.solve_over(spec, span_sources(12) | {'price': [1.0, 2.0]}, {**WINDOWS, 'horizon': [3, 4]})
            assert 'horizon keeps' not in str(refused.value), 'the horizon list is not reached'

    class TestHowFarAWindowReads:
        def test_a_reach_a_mapping_decides_is_refused_with_the_table_named(self) -> None:
            """A shift within the groups of a mapping reaches as far as the groups do, which the driver does not compute."""
            spec = override(
                WINDOW,
                [
                    {
                        'dimensions': {'day': {'dtype': 'int', 'ordered': True}},
                        'mappings': {'snapshot': {'day': {'dim': 'day'}}},
                        'parameters': {'day_cap': {'dims': ['day']}},
                        'constraints': {
                            'extra': {
                                'dims': ['snapshot', 'generator'],
                                'expression': (
                                    'p >= shift(p, along=snapshot, offset=1, within=snapshot[day], edge=0)'
                                    ' - at(day_cap, by=snapshot[day])'
                                ),
                            }
                        },
                    }
                ],
            )
            with pytest.raises(sps.errors.SpecsolveError, match=re.escape("constraint 'extra': through snapshot[day]")):
                sps.solve_over(spec, span_sources(8), WINDOWS)

    class TestWhatACarryHandsOn:
        @pytest.mark.parametrize('carry', [pytest.param({'soc_initial': 'nope'}, id='a-name-neither-side-declares')])
        def test_a_carry_that_cannot_line_up_says_so_before_anything_solves(self, carry: dict) -> None:
            """Whether a carry lines up is answerable from its two entries and the axis, which advances along one dimension."""
            with pytest.raises(sps.errors.SpecsolveError, match='does not declare'):
                sps.solve_over(WINDOW, span_sources(12), {**WINDOWS, 'carry': carry})

        def test_every_carry_is_checked_against_the_spec_before_any_against_its_seed(self) -> None:
            """A carry that names no variable is refused ahead of an earlier carry with no seed (#2369)."""
            over = {**WINDOWS, 'carry': {'soc_initial': 'soc', 'p_max': 'nope'}}
            with pytest.raises(sps.errors.SpecsolveError, match="carry reads variable 'nope'") as refused:
                sps.solve_over(WINDOW, _unseeded(), over)
            assert 'from the second slice on' not in str(refused.value), 'the seed is not reached'
