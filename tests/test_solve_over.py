"""solve_over: what a sweep refuses before it cuts a slice, the key a slice is read under, and what a carry hands on."""

from __future__ import annotations

import datetime
import re

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from tests.helpers import by_coordinate, named_spec, sweep_shapes
from tests.models import DISPATCH, DISPATCH_SPEC, MULTI_STORE, WINDOW, scenario_sources, span_sources

#: A sweep over the scenarios of [`scenario_sources`][tests.models.scenario_sources], as plain data.
SCENARIOS = {'each': 'label', 'dim': 'scenario'}

#: Contiguous windows of four snapshots, as plain data.
WINDOWS = {'each': 'window', 'dim': 'snapshot', 'horizon': 4, 'lookahead': 0}

MYOPIC = named_spec('solve_over_myopic')

#: [`MYOPIC`][] with its periods declared, so what one period builds is a row of the model's own.
PATHWAY = override(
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

#: What declares the scenarios of [`scenario_sources`][tests.models.scenario_sources] in a dispatch.
WITH_SCENARIOS = {
    'dimensions': {'scenario': {'dtype': 'str'}},
    'parameters': {'load': {'dims': ['snapshot', 'scenario']}},
    'variables': {'p': {'dims': ['snapshot', 'scenario', 'generator']}},
    'constraints': {'balance': {'dims': ['snapshot', 'scenario']}},
}

#: Dispatch over the scenarios it declares, which nothing ties together.
SCENARIO_DISPATCH = override(DISPATCH_SPEC, [WITH_SCENARIOS])

#: [`SIZED`][] over the scenarios it declares, in which one size serves every scenario of a single solve.
SCENARIO_SIZED = override(
    SIZED, [WITH_SCENARIOS, {'constraints': {'within': {'dims': ['snapshot', 'scenario', 'generator']}}}]
)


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


def _pathway() -> dict[str, pl.DataFrame]:
    """[`MYOPIC`][]'s data: no capacity to start from, and a demand that grows over three periods."""
    return {
        'generator': pl.DataFrame({'generator': ['wind', 'gas']}),
        'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [1.0, 50.0]}),
        'existing': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [0.0, 0.0]}),
        'demand': pl.DataFrame({'period': [1, 2, 3], 'value': [10.0, 25.0, 40.0]}),
    }


def _declared_scenarios() -> dict[str, object]:
    """The scenario sources with the labels of the scenarios, in an order that is not the sorted one."""
    return scenario_sources() | {'scenario': ['low', 'mid', 'high']}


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
        def test_an_axis_naming_a_column_no_source_carries_says_so(self) -> None:
            """A label sweep reads its labels off the sources, so an axis no source carries has nothing to cut."""
            with pytest.raises(sps.errors.DataError, match="no source carries a 'draw' column"):
                sps.solve_over(DISPATCH_SPEC, scenario_sources(), {'each': 'label', 'dim': 'draw'})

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
                    r"takes 'each' and \['dim', 'carry', 'key_name'\].*\['carries'\] is not one of them",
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

        def test_a_window_over_a_dimension_the_spec_does_not_declare_is_refused_by_name(self) -> None:
            """A window cuts a declared dimension, and the refusal names the near miss and the axis for a column of the data."""
            with pytest.raises(
                sps.errors.SpecsolveError, match=r"EachWindow\('snapshots'\).*Did you mean 'snapshot'"
            ) as refused:
                sps.solve_over(WINDOW, span_sources(8), {**WINDOWS, 'dim': 'snapshots'})
            assert 'is sliced with EachLabel' in str(refused.value), 'the refusal names the axis for a column'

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

    class TestEachLabelOfADimensionTheSpecDeclares:
        @pytest.mark.parametrize('shape', sweep_shapes())
        def test_the_answer_is_the_one_of_a_spec_without_the_dimension(self, shape, tmp_path) -> None:
            """Each label is solved on its own, so an entry over the dimension and one that is not are both keyed by it, once."""
            declared = shape(tmp_path, SCENARIO_SIZED, _declared_scenarios(), SCENARIOS)
            without = sps.solve_over(SIZED, scenario_sources(), SCENARIOS)
            assert declared.keys == ['low', 'mid', 'high'], 'the slices run in the order of the labels in the sources'
            objectives = dict(without.records.select('scenario', 'objective').iter_rows())
            assert dict(declared.records.select('scenario', 'objective').iter_rows()) == pytest.approx(objectives), (
                'each scenario has the objective of its own model'
            )
            for name in ('p', 'size'):
                answer = declared.primal(name)
                assert answer.columns == without.primal(name).columns, 'the key comes first, and stands there once'
                assert by_coordinate(answer) == pytest.approx(by_coordinate(without.primal(name))), (
                    f'{name} is what the scenario alone gives, a size of its own included'
                )

        def test_one_spec_solves_the_labels_together_or_each_on_its_own(self) -> None:
            """Nothing ties the scenarios together, so their objectives add up to the one of a single solve."""
            alone = sps.solve_over(SCENARIO_DISPATCH, _declared_scenarios(), SCENARIOS)
            together = sps.solve(SCENARIO_DISPATCH, _declared_scenarios())
            assert alone.records['objective'].sum() == pytest.approx(together.objective), 'the same total either way'

        @pytest.mark.parametrize('shape', sweep_shapes('read', 'scanned', 'archived'))
        def test_an_expression_off_the_archive_is_valued_at_each_label(self, shape, tmp_path) -> None:
            """A sum over every dimension is one number per slice, where a window has no answer to give for it."""
            sweep = shape(tmp_path, SCENARIO_DISPATCH, _declared_scenarios(), SCENARIOS)
            assert dict(sweep.evaluate('sum(p * cost)').iter_rows()) == pytest.approx(
                dict(sweep.records.select('scenario', 'objective').iter_rows())
            ), 'the cost of a slice is its objective'
            assert sweep.evaluate('p * cost').columns == ['scenario', 'generator', 'snapshot', 'value'], 'the key once'

        def test_a_label_that_has_no_solution_leaves_the_others_solved(self) -> None:
            """One scenario asks for more than the generators give, and its record says so beside the answers of the rest."""
            sources = _declared_scenarios()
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
            sources = _pathway() | {'period': [1, 2, 3]}
            without = sps.solve_over(MYOPIC, _pathway(), PERIODS)
            sweep = sps.solve_over(PATHWAY, sources, PERIODS, archive=tmp_path / 'run')
            assert by_coordinate(sweep.primal('build')) == pytest.approx(by_coordinate(without.primal('build'))), (
                'each period builds on what the one before it ended with'
            )
            (tmp_path / 'run' / 'answer' / 'record' / '000002.parquet').unlink()
            resumed = sps.solve_over(PATHWAY, sources, PERIODS, archive=tmp_path / 'run')
            assert resumed.records['objective'].to_list() == pytest.approx(without.records['objective'].to_list()), (
                'the last period starts from the one read back'
            )
            for held in (sweep, sps.read_archive(tmp_path / 'run')):
                with sps.build_slice(PATHWAY, sources, PERIODS, 3, sweep=held) as model:
                    assert model.solve().objective == pytest.approx(without.records['objective'][2]), (
                        'the slice is built from the period before it'
                    )

        @pytest.mark.parametrize('given', [None, 'its-own-sweep', 'one-solve'])
        def test_a_start_reaches_each_label(self, given: str | None) -> None:
            """An earlier answer is cut to each label as a source is, whether it is keyed by the label or lacks it."""
            sources = _declared_scenarios()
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
                                'dimensions': {'period': {'ordered': True}},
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
                    PATHWAY,
                    {'key_name': 'draw'},
                    "key_name='draw' .* the answer already has a 'period' column",
                    id='a-key-named-otherwise',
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
            """What the model ties together, reads ahead or already names is refused before a slice is taken."""
            with pytest.raises(sps.errors.SpecsolveError, match=refusal):
                sps.solve_over(spec, _pathway() | {'period': [1, 2, 3]}, {'each': 'label', 'dim': 'period', **over})

    class TestTheKeyASliceIsReadUnder:
        def test_a_slice_key_with_the_reserved_prefix_is_refused_in_any_letter_case(self) -> None:
            """A query engine reads Specsolve_x as specsolve_x, so the reserved prefix is refused in any letter case."""
            with pytest.raises(
                sps.errors.SpecsolveError, match=re.escape("key_name='specsolve_case' starts with 'specsolve_'")
            ):
                sps.solve_over(DISPATCH_SPEC, scenario_sources(), {**SCENARIOS, 'key_name': 'specsolve_case'})

        @pytest.mark.parametrize('key_name', ['value', 'status', 'termination_condition', 'objective'], ids=str)
        def test_a_key_that_collides_with_a_fixed_column_is_refused(self, key_name: str) -> None:
            """A key named like a column every table or the record carries would replace that column rather than join it."""
            with pytest.raises(sps.errors.SpecsolveError, match=rf"key_name='{key_name}' .* column"):
                sps.solve_over(DISPATCH_SPEC, scenario_sources(), {**SCENARIOS, 'key_name': key_name})

        @pytest.mark.parametrize(
            'key_name', ['columns', 'rows', 'solves', 'solver_instances', 'build_seconds'], ids=str
        )
        def test_a_key_named_like_a_metrics_column_is_refused_before_a_slice_is_solved(self, key_name: str) -> None:
            """The metrics of a sweep carry the key beside every metric, so a key named like one is refused before a slice is solved."""
            with pytest.raises(sps.errors.SpecsolveError, match=rf"key_name='{key_name}' .* column"):
                sps.solve_over(DISPATCH_SPEC, scenario_sources(), {**SCENARIOS, 'key_name': key_name})

    class TestWhatASweepRefusesInItsData:
        def test_a_row_with_no_label_in_the_sliced_column_is_refused_by_name(self) -> None:
            """A null among the labels of the axis is refused with the source and the rewrite, before the keys are sorted."""
            load = pl.DataFrame(
                {
                    'scenario': ['low'] * 4 + [None] * 4 + ['high'] * 4,
                    'snapshot': [0, 1, 2, 3] * 3,
                    'value': [5.0, 6.0, 7.0, 8.0, 10.0, 11.0, 12.0, 13.0, 15.0, 16.0, 17.0, 18.0],
                }
            )
            with pytest.raises(sps.errors.DataError, match="source 'load' holds a null 'scenario'") as refused:
                sps.solve_over(DISPATCH_SPEC, scenario_sources() | {'load': load}, SCENARIOS)
            assert "drop_nulls('scenario')" in str(refused.value), 'the refusal names the rewrite'

        @pytest.mark.parametrize(
            ('load_label', 'cost_label', 'types'),
            [
                pytest.param(1, 'a', 'str and int', id='an-int-and-a-str'),
                pytest.param(
                    datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC),
                    datetime.datetime(2021, 1, 1),
                    'datetime and datetime in UTC',
                    id='aware-and-naive',
                ),
                pytest.param(
                    datetime.date(2020, 1, 1), datetime.datetime(2021, 1, 1), 'datetime and Date', id='a-date'
                ),
                pytest.param(1, 2.5, 'float and int', id='an-int-and-a-float'),
                pytest.param(0, True, 'bool and int', id='an-int-and-a-bool'),
            ],
        )
        def test_two_sources_that_type_the_axis_apart_are_refused_by_name(
            self, load_label: object, cost_label: object, types: str
        ) -> None:
            """Two sources that carry the sliced column as two types are refused by their schemas, before a label is read."""
            load = pl.DataFrame({'draw': [load_label] * 4, 'snapshot': [0, 1, 2, 3], 'value': [5.0, 6.0, 7.0, 8.0]})
            cost = pl.DataFrame({'draw': [cost_label] * 2, 'generator': ['wind', 'gas'], 'value': [1.0, 50.0]})
            with pytest.raises(
                sps.errors.DataError, match=re.escape(f"sources 'cost' and 'load' carry 'draw' as {types}")
            ) as refused:
                sps.solve_over(
                    DISPATCH_SPEC, {**DISPATCH.sources, 'load': load, 'cost': cost}, {'each': 'label', 'dim': 'draw'}
                )
            assert "Cast 'draw' in one of them" in str(refused.value), 'the refusal names the rewrite'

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
                    WINDOW,
                    span_sources(12),
                    {**SCENARIOS, 'carry': {'soc_initial': 'soc'}},
                    ("collapses 'snapshot', and this axis advances along none", 'Reduce'),
                    id='a-label-sweep-collapsing-a-dimension-it-does-not-advance-along',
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

        def test_a_source_short_of_a_coordinate_of_the_axis_is_reported(self) -> None:
            """A cost that stops at period 2 leaves period 3 free, and the warning names the source, the label and a source that has it."""
            cost = pl.DataFrame(
                {'period': [1, 1, 2, 2], 'generator': ['wind', 'gas', 'wind', 'gas'], 'value': [1.0, 50.0, 1.0, 50.0]}
            )
            spec = override(MYOPIC, [{'parameters': {'cost': {'missing': 0}}}])
            over = {'each': 'label', 'dim': 'period', 'carry': {'existing': 'total'}}
            with pytest.warns(
                sps.errors.SpecsolveWarning, match=re.escape("'cost' has no rows for period 3, which 'demand' has")
            ):
                runs = sps.solve_over(spec, _pathway() | {'cost': cost}, over)
            assert runs.records['objective'].to_list() == [10.0, 15.0, 0.0], 'period 3 builds for free, exactly'

        def test_a_myopic_pathway_carries_a_whole_vector(self) -> None:
            """A carry between two entries over the same dimension drops nothing, so each period builds only the increment."""
            runs = sps.solve_over(
                MYOPIC, _pathway(), {'each': 'label', 'dim': 'period', 'carry': {'existing': 'total'}}
            )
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
        @pytest.mark.parametrize('key_name', ['Specsolve_case', 'SPECSOLVE_CASE'], ids=str)
        def test_a_slice_key_with_the_reserved_prefix_is_refused_in_any_letter_case(self, key_name: str) -> None:
            """A query engine reads Specsolve_x as specsolve_x, so the reserved prefix is refused in any letter case."""
            with pytest.raises(
                sps.errors.SpecsolveError, match=re.escape(f"key_name='{key_name}' starts with 'specsolve_'")
            ):
                sps.solve_over(DISPATCH_SPEC, scenario_sources(), {**SCENARIOS, 'key_name': key_name})

        @pytest.mark.parametrize(
            ('spec', 'sources', 'over', 'refusal', 'unsaid'),
            [
                pytest.param(
                    DISPATCH_SPEC,
                    scenario_sources(),
                    {'each': 'label', 'dim': 'draw', 'key_name': 'snapshot'},
                    re.escape("key_name='snapshot' is a dimension the spec declares"),
                    'no source carries',
                    id='a-label-no-source-carries',
                ),
                pytest.param(
                    WINDOW,
                    span_sources(12),
                    {**WINDOWS, 'horizon': [3, 4], 'key_name': 'value'},
                    r"key_name='value' .* column",
                    'horizon keeps',
                    id='a-horizon-list-that-stops-short',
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
