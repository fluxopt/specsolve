"""Table shapes: a join onto a product, a dimension with members and its labels, two mappings into one dimension.

Where only the relational lane is checked, each optimum is hand-derived and the LP file re-solved to it. A join onto a
pair is in ``test_group_onto_a_pair.py``, and a self-map in ``test_self_map.py``.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from tests.helpers import named_spec, primal_by_coordinate, solve_written_file, with_dimension
from tests.models import TIMINGS_GROUPED

if TYPE_CHECKING:
    from pathlib import Path

    from mathspec.spec import Spec

#: Solver precision, as the differential harness holds it.
RTOL = 1e-9


def _solved(spec: Spec, sources: dict[str, Any], tmp_path: Path) -> tuple[float, dict[str, Any]]:
    """The objective the relational lane reaches, checked against the LP file it writes, and the primals asked for."""
    with sps.build(spec, sources) as model:
        model.write(tmp_path / 'model.lp')
        result = model.solve()
        assert result.is_ok, f'the relational lane reached no solution: {result.status}'
        objective = result.objective
        primals = {
            name: primal_by_coordinate(result, name, *variable.dims) for name, variable in spec.variables.items()
        }
    assert solve_written_file(tmp_path / 'model.lp') == pytest.approx(objective, rel=RTOL), (
        'the written LP file re-solves to a different objective than the lane reached'
    )
    return objective, primals


def _narrowed_sum_spec(expression: str) -> Spec:
    return override(
        TIMINGS_GROUPED,
        [
            {
                'parameters': {'cap': {'dims': ['bus']}},
                'constraints': {'balance': {'expression': expression}},
                'objective': {'sense': 'maximize'},
            }
        ],
    )


NARROWED_SUM_SOURCES = {
    'generator': ['g1', 'g2'],
    'bus': ['a', 'b'],
    'generator.bus': pl.DataFrame({'generator': ['g1', 'g2'], 'bus': ['a', 'b']}),
    'p_max': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [10.0, 10.0]}),
    'load': pl.DataFrame({'bus': ['a', 'b'], 'value': [1.0, 2.0]}),
    'cap': pl.DataFrame({'bus': ['a', 'b'], 'value': [4.0, 4.0]}),
}


#: A cap per bus over the generators a dimension with members connects to it.
MEMBERS = named_spec('dimension_tables_members')


def _members_sources() -> dict[str, Any]:
    """g1 connected to buses a and b, g2 to b alone, and nothing to c."""
    return {
        'generator': ['g1', 'g2'],
        'bus': ['a', 'b', 'c'],
        'connection': pl.DataFrame({'generator': ['g1', 'g1', 'g2'], 'bus': ['a', 'b', 'b']}),
        'p_max': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [10.0, 10.0]}),
        'load': pl.DataFrame({'bus': ['a', 'b', 'c'], 'value': [5.0, 5.0, 5.0]}),
        'w': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [1.0, 2.0]}),
    }


PERIODS = [1, 2, 3, 4]

#: Each generator's own seasons: `g1` splits the year in half, `g2` after one period.
SEASON_OF = pl.DataFrame(
    {
        'generator': ['g1'] * 4 + ['g2'] * 4,
        'period': PERIODS * 2,
        'season': ['summer', 'summer', 'winter', 'winter', 'summer', 'winter', 'winter', 'winter'],
    }
)


def _member_partition_sources() -> dict[str, Any]:
    return {
        'generator': ['g1', 'g2'],
        'period': PERIODS,
        'season': ['summer', 'winter'],
        'gen_period': SEASON_OF.select('generator', 'period'),
        'gen_period.season': SEASON_OF,
    }


#: A chain a → b → c, and a self-loop at c that the where excludes.
ENDS = pl.DataFrame({'line': ['l1', 'l2', 'l3'], 'bus0': ['a', 'b', 'c'], 'bus1': ['b', 'c', 'c']})


def _ends_sources() -> dict[str, Any]:
    return {
        'line': ['l1', 'l2', 'l3'],
        'bus': ['a', 'b', 'c'],
        'line.bus0': ENDS.select('line', 'bus0'),
        'line.bus1': ENDS.select('line', 'bus1'),
        'load': pl.DataFrame({'bus': ['a', 'b', 'c'], 'value': [0.0, 0.0, 5.0]}),
        'cost': pl.DataFrame({'bus': ['a', 'b', 'c'], 'value': [1.0, 2.0, 3.0]}),
    }


#: A cap per unit, where a unit is a (period, plant) tuple and three of the four are listed.
UNITS_SPEC = named_spec('dimension_tables_units')
UNITS = {'period': [1, 2], 'plant': ['a', 'b'], 'unit': pl.DataFrame({'period': [1, 1, 2], 'plant': ['a', 'b', 'a']})}

#: The caps 1, 2 and 4, one struct of the members per listed unit.
STRUCT_CAP = pl.DataFrame(
    {
        'unit': [{'period': 1, 'plant': 'a'}, {'period': 1, 'plant': 'b'}, {'period': 2, 'plant': 'a'}],
        'value': [1.0, 2.0, 4.0],
    }
)
#: Those caps as a dict keyed by the tuples.
TUPLE_CAP = {(1, 'a'): 1.0, (1, 'b'): 2.0, (2, 'a'): 4.0}
#: Those caps with one column per member.
MEMBERS_CAP = pl.DataFrame({'plant': ['a', 'b', 'a'], 'period': [1, 1, 2], 'value': [1.0, 2.0, 4.0]})


def _start_from_pandas(result: sps.types.Result) -> dict[str, Any]:
    """A start holding *result*'s pandas table of ``x``, skipped where pandas is not installed."""
    pytest.importorskip('pandas')
    return {'primal': {'x': result.to_pandas('x')}}


class TestContract:
    class TestSeveralValueColumns:
        """One join onto a product of dimensions."""

        def test_the_factor_over_the_landed_dimension_multiplies_outside(self, tmp_path):
            """The rewrite the refusal of a join onto a carried dimension names, and the answer it reaches."""
            spec = _narrowed_sum_spec('load * sum(p, over=generator, by=generator[bus]) <= cap')
            objective, primals = _solved(spec, NARROWED_SUM_SOURCES, tmp_path)
            assert primals['p'] == pytest.approx({'g1': 4.0, 'g2': 2.0}), "each generator weighed by its own bus's load"
            assert objective == pytest.approx(6.0, rel=RTOL), '4 under a load of 1, and 2 under a load of 2'

        def test_a_walk_onto_a_dimension_the_operand_carries_is_refused_and_names_the_rewrite(self):
            """A join brings the dimension it lands on, so an operand that already carries it is refused."""
            says = "sum(by=generator[bus]) groups by ['bus'], which the expression already carries"
            with pytest.raises(sps.errors.DimensionError, match=re.escape(says)):
                sps.check(_narrowed_sum_spec('sum(load * p, over=generator, by=generator[bus]) <= cap'))

    class TestADimensionWithMembers:
        """A dimension with members, whose labels are the tuples it lists."""

        def test_a_sum_through_a_dimension_with_members_counts_a_label_in_every_group_it_is_listed_with(self):
            """g1 is connected to both buses, so its term is in two sums and bus b holds both generators under one limit."""
            from tests.differential import differential

            with differential(MEMBERS, _members_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(5.0, rel=1e-9, abs=1e-9), 'b caps g1 and g2 together at 5'

        def test_a_dimension_with_members_listing_a_tuple_twice_is_refused(self):
            """A label of a dimension with members is its whole tuple, so a tuple listed twice is one label twice."""
            twice = pl.DataFrame({'generator': ['g1', 'g1', 'g2', 'g1'], 'bus': ['a', 'b', 'b', 'a']})
            says = "dimension 'connection' holds 1 key(s) more than once: bus=a, generator=g1"
            with pytest.raises(sps.errors.DataError, match=re.escape(says)):
                sps.solve(MEMBERS, _members_sources() | {'connection': twice}).close()

    class TestAPartitionByAMappingOfADimensionWithMembers:
        """A mapping of a dimension with members, keyed on more than the dimension it joins on."""

        def test_a_shift_grouped_by_a_mapping_of_a_dimension_with_members_stays_inside_each_generators_own_season(
            self, tmp_path
        ):
            """The neighbour is the period before in this generator's season, so each season ramps from its own edge."""
            spec = named_spec('member_mappings_seasons')
            objective, primals = _solved(spec, _member_partition_sources(), tmp_path)
            assert objective == pytest.approx(13.0, rel=RTOL), "g1's 1 + 2 twice, and g2's 1 beside 1 + 2 + 3"
            assert primals['p'][('g2', 4)] == pytest.approx(3.0), "the third period of g2's winter ramps to 3"
            assert primals['p'][('g1', 3)] == pytest.approx(1.0), "g1's winter restarts from its edge"

        def test_a_window_grouped_by_a_mapping_of_a_dimension_with_members_stops_at_each_generators_own_season_edge(
            self, tmp_path
        ):
            """A window of two stays inside each (generator, season) group; across the axis it reaches 6 a generator."""
            spec = named_spec(
                'member_mappings_seasons',
                {
                    'constraints': {
                        'rule': {
                            'dims': ['generator', 'period'],
                            'expression': 'sum_back(p, along=period, window=2, within=gen_period[season]) <= 3',
                        }
                    }
                },
            )
            objective, _primals = _solved(spec, _member_partition_sources(), tmp_path)
            assert objective == pytest.approx(15.0, rel=RTOL), "g1's 3 per season, and g2's 3 beside 3 + 0 + 3"

        def test_a_position_grouped_by_a_mapping_of_a_dimension_with_members_marks_each_generators_own_first_period(
            self, tmp_path
        ):
            """`position(period, within=gen_period[season]) == 0` is the first period of each (generator, season) group."""
            spec = named_spec(
                'member_mappings_seasons',
                {
                    'constraints': {
                        'rule': {
                            'dims': ['generator', 'period'],
                            'where': 'position(period, within=gen_period[season]) == 0',
                            'expression': 'p <= 0',
                        }
                    }
                },
            )
            objective, primals = _solved(spec, _member_partition_sources(), tmp_path)
            pinned = sorted(coordinate for coordinate, value in primals['p'].items() if value == 0.0)
            assert pinned == [('g1', 1), ('g1', 3), ('g2', 1), ('g2', 2)], 'the first period of each generator-season'
            assert objective == pytest.approx(20.0, rel=RTOL), 'the four unpinned coordinates at their bound of 5'

        def test_a_tuple_the_mapping_leaves_out_reaches_nothing(self, tmp_path):
            """`g2` in period 4 is in no season, so it has no neighbour, its row is not built and it runs to its bound."""
            sources = _member_partition_sources()
            sources['gen_period.season'] = SEASON_OF.filter(~((pl.col('generator') == 'g2') & (pl.col('period') == 4)))
            spec = named_spec('member_mappings_seasons')
            objective, primals = _solved(spec, sources, tmp_path)
            assert primals['p'][('g2', 4)] == pytest.approx(5.0), 'in no group, so no rule reaches it'
            assert objective == pytest.approx(6.0 + (1.0 + 3.0) + 5.0, rel=RTOL), (
                "g1 unchanged, g2's shortened winter, and the ungrouped pair at its bound"
            )

    class TestTwoColumnsOverOneDimension:
        """A line's two ends, two mappings in one table."""

        def test_one_table_walked_to_each_of_its_two_ends_is_the_nodal_balance(self, tmp_path):
            """Flow enters at `bus1` and leaves at `bus0`, so the cheap generator at `a` serves the load at `c`."""
            objective, primals = _solved(named_spec('dimension_tables_ends'), _ends_sources(), tmp_path)
            assert objective == pytest.approx(5.0, rel=RTOL), 'the load at c served from a at cost 1'
            assert primals['gen'] == pytest.approx({'a': 5.0, 'b': 0.0, 'c': 0.0}), 'the cheapest bus generates it all'
            assert primals['f'] == pytest.approx({'l1': 5.0, 'l2': 5.0}), (
                'along the chain, and the self-loop has no column'
            )

        def test_a_where_compares_two_mappings_of_one_subject_row_by_row(self):
            """line[bus0] != line[bus1] excludes the self-loop l3 and nothing else."""
            with sps.solve(named_spec('dimension_tables_ends'), _ends_sources()) as result:
                assert primal_by_coordinate(result, 'f', 'line') == pytest.approx(
                    {'l1': 5.0, 'l2': 5.0}, rel=1e-9, abs=1e-9
                ), 'l1 and l2 carry the load, and l3 has no column'

        def test_both_lanes_carry_a_member_through_a_dimension_with_members_over_a_dimension_and_its_alias(self):
            """start is an alias of snapshot, and the one start made opens the cheapest window, from 1 over 1 and 2."""
            from tests.differential import differential

            sources = {
                'snapshot': [0, 1, 2, 3],
                'cover': pl.DataFrame({'start': [0, 0, 1, 1, 2, 2, 3], 'snapshot': [0, 1, 1, 2, 2, 3, 3]}),
                'cost': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [5.0, 1.0, 1.0, 5.0]}),
            }
            with differential(named_spec('dimension_tables_two_roles'), sources) as run:
                assert run.result.objective == pytest.approx(2.0, rel=1e-9, abs=1e-9), 'the window over 1 and 2'

    class TestAnAlias:
        """An alias of a dimension, read through the mappings of that dimension."""

        def test_an_alias_reads_the_mappings_of_its_dimension(self):
            """peer aliases bus, so peer[zone] reads the source of bus[zone], and only a and b sit in zone n, each capped at its 3."""
            from tests.differential import differential

            sources = {
                'bus': ['a', 'b', 'c'],
                'zone': ['n', 's'],
                'bus.zone': pl.DataFrame({'bus': ['a', 'b', 'c'], 'zone': ['n', 'n', 's']}),
                'cap': pl.DataFrame({'zone': ['n', 's'], 'value': [3.0, 4.0]}),
            }
            with differential(named_spec('dimension_tables_peers_in_a_zone'), sources) as run:
                assert run.result.objective == pytest.approx(6.0, rel=1e-9, abs=1e-9), 'a and b at 3 each'
                assert primal_by_coordinate(run.result, 'g', 'peer') == pytest.approx(
                    {'a': 3.0, 'b': 3.0}, rel=1e-9, abs=1e-9
                ), 'only a and b sit in zone n, and c has no column'

    class TestALabelOfADimensionWithMembers:
        """A label of a dimension with members is a struct of its members, its fields in the order they sort in."""

        def test_a_parameter_over_a_dimension_with_members_is_a_struct_column_on_both_lanes(self):
            """A parameter over a dimension with members holds one struct of the members per row."""
            from tests.differential import differential

            with differential(UNITS_SPEC, {**UNITS, 'cap': STRUCT_CAP}) as run:
                assert run.result.objective == pytest.approx(7.0, rel=1e-9, abs=1e-9), 'each struct caps its own unit'

        @pytest.mark.parametrize(
            ('cap', 'objective'),
            [
                pytest.param(
                    pl.DataFrame(
                        {
                            'unit': [
                                {'plant': 'a', 'period': 1},
                                {'plant': 'b', 'period': 1},
                                {'plant': 'a', 'period': 2},
                            ],
                            'value': [1.0, 2.0, 4.0],
                        }
                    ),
                    7.0,
                    id='a-struct-with-its-fields-in-another-order',
                ),
                pytest.param(3.0, 9.0, id='one-number-over-every-listed-tuple'),
                pytest.param([1.0, 2.0, 4.0], 7.0, id='a-sequence-along-the-tuples-in-listed-order'),
                pytest.param(TUPLE_CAP, 7.0, id='a-dict-keyed-by-a-tuple-in-field-order'),
                pytest.param(MEMBERS_CAP, 7.0, id='a-column-per-member'),
                pytest.param(MEMBERS_CAP.lazy(), 7.0, id='a-lazy-table-with-a-column-per-member'),
                pytest.param(
                    STRUCT_CAP.with_columns(period=pl.lit(9), plant=pl.lit('z')),
                    7.0,
                    id='a-struct-beside-columns-named-as-members-which-are-ignored',
                ),
            ],
        )
        def test_a_parameter_over_a_dimension_with_members_takes_each_shape_of_source(self, cap, objective):
            """A struct's fields match by name, one number spreads over every listed tuple, a sequence runs along them in listed order, a dict is keyed by a tuple of the members in field order, and a table may carry a column per member."""
            with sps.solve(UNITS_SPEC, {**UNITS, 'cap': cap}) as result:
                assert result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'each unit at its own cap'

        @pytest.mark.parametrize(
            ('cap', 'says'),
            [
                pytest.param(
                    MEMBERS_CAP.drop('plant'),
                    ["missing columns ['unit']", "'unit' is a dimension with members ['period', 'plant']"],
                    id='a-column-for-one-member-of-two',
                ),
                pytest.param(
                    MEMBERS_CAP.with_columns(plant=pl.Series(['a', None, 'a'])),
                    ["that are not 'unit' labels"],
                    id='a-null-in-a-member-column',
                ),
                pytest.param(
                    pl.concat([MEMBERS_CAP, MEMBERS_CAP.head(1)]),
                    ['more than one row'],
                    id='member-columns-with-one-tuple-twice',
                ),
                pytest.param(
                    pl.DataFrame({'unit': [{'plant': 'a'}, {'plant': 'b'}, {'plant': 'a'}], 'value': [1.0, 2.0, 4.0]}),
                    ["a label of 'unit' is one label of each of its members ['period', 'plant']"],
                    id='a-struct-short-of-a-member',
                ),
                pytest.param(
                    pl.DataFrame(
                        {
                            'unit': [
                                {'period': '1', 'plant': 'a'},
                                {'period': '1', 'plant': 'b'},
                                {'period': '2', 'plant': 'a'},
                            ],
                            'value': [1.0, 2.0, 4.0],
                        }
                    ),
                    ["parameter 'cap', in 'unit',"],
                    id='a-field-of-another-type-than-its-member',
                ),
                pytest.param(
                    pl.DataFrame(
                        {'unit': [{'period': 1, 'plant': 'a'}, {'period': 2, 'plant': 'b'}], 'value': [1.0, 2.0]}
                    ),
                    ["that are not 'unit' labels"],
                    id='a-tuple-of-known-members-the-dimension-does-not-list',
                ),
            ],
        )
        def test_a_column_over_a_dimension_with_members_that_holds_no_label_of_it_is_refused(self, cap, says):
            """Member columns that are no label of each row, a struct short of a member or with a field of another type, and an unlisted tuple are no labels of the dimension."""
            with pytest.raises(sps.errors.DataError) as refused:
                sps.build(UNITS_SPEC, {**UNITS, 'cap': cap}).close()
            for words in says:
                assert words in str(refused.value), f'the refusal does not say {words!r}'

        @pytest.mark.parametrize(
            'key',
            [pytest.param(('a', 1, 'x'), id='a-tuple-of-three'), pytest.param('a', id='a-bare-label')],
        )
        def test_a_dict_key_that_is_no_tuple_of_the_members_is_refused(self, key):
            with pytest.raises(sps.errors.DataError, match=r'Key it by a tuple of them, in that order'):
                sps.build(UNITS_SPEC, {**UNITS, 'cap': {key: 1.0}}).close()

        @pytest.mark.parametrize(
            'shaped',
            [
                pytest.param(lambda pd, cap: pd.Series(cap.values(), index=list(cap)), id='a-series'),
                pytest.param(
                    lambda pd, cap: pd.Series(cap.values(), index=list(cap)).rename_axis('unit'), id='a-named-series'
                ),
                pytest.param(lambda pd, cap: pd.DataFrame({'unit': list(cap), 'value': cap.values()}), id='a-table'),
                pytest.param(
                    lambda pd, cap: pd.Series(
                        cap.values(),
                        index=pd.MultiIndex.from_tuples([(b, a) for a, b in cap], names=['plant', 'period']),
                    ),
                    id='a-multi-index-with-its-levels-in-another-order',
                ),
            ],
        )
        def test_pandas_labels_are_read_as_dict_keys_are(self, shaped):
            """A pandas index or column of tuples was refused as values of more than one type (#2443)."""
            pd = pytest.importorskip('pandas')
            with sps.solve(UNITS_SPEC, {**UNITS, 'cap': shaped(pd, TUPLE_CAP)}) as result:
                assert result.objective == pytest.approx(7.0, rel=RTOL), 'each unit at its own cap'

        def test_a_multi_index_is_refused_where_its_levels_are_not_named_after_the_members(self):
            """Levels without the members' names could only be matched by their order, which is a guess."""
            pd = pytest.importorskip('pandas')
            cap = pd.Series(TUPLE_CAP.values(), index=pd.MultiIndex.from_tuples(TUPLE_CAP))
            with pytest.raises(sps.errors.DataError, match=r"levels \[None, None\].*\['period', 'plant'\]"):
                sps.build(UNITS_SPEC, {**UNITS, 'cap': cap}).close()

        def test_a_multi_index_covers_a_second_dimension_beside_the_members(self):
            pd = pytest.importorskip('pandas')
            spec = override(
                UNITS_SPEC,
                [{'dimensions': {'mode': {'dtype': 'str'}}, 'parameters': {'q': {'dims': ['unit', 'mode']}}}],
            )
            index = pd.MultiIndex.from_tuples([('m', *key) for key in TUPLE_CAP], names=['mode', 'period', 'plant'])
            sources = {**UNITS, 'cap': TUPLE_CAP, 'mode': ['m'], 'q': pd.Series([1.0, 2.0, 4.0], index=index)}
            assert sps.tidy(spec, sources)['q'].select('unit', 'mode', 'value').rows() == [
                ({'period': 1, 'plant': 'a'}, 'm', 1.0),
                ({'period': 1, 'plant': 'b'}, 'm', 2.0),
                ({'period': 2, 'plant': 'a'}, 'm', 4.0),
            ], 'the member levels are packed, and the level of the other dimension stays its column'

        def test_a_parquet_file_with_a_column_per_member_is_a_source(self, tmp_path):
            MEMBERS_CAP.write_parquet(tmp_path / 'cap.parquet')
            with sps.solve(UNITS_SPEC, {**UNITS, 'cap': tmp_path / 'cap.parquet'}) as result:
                assert result.objective == pytest.approx(7.0, rel=RTOL), 'each unit at its own cap'

        def test_a_pandas_table_of_a_result_is_a_source(self):
            pytest.importorskip('pandas')
            with sps.solve(UNITS_SPEC, {**UNITS, 'cap': TUPLE_CAP}) as result:
                table = result.to_pandas('x')
            with sps.solve(UNITS_SPEC, {**UNITS, 'cap': table}) as again:
                assert again.objective == pytest.approx(7.0, rel=RTOL), 'the caps are the values the result gave'

        @pytest.mark.parametrize(
            ('keys', 'says'),
            [
                pytest.param([(1, 'a'), (1, 'a')], 'more than one row', id='one-tuple-twice'),
                pytest.param([(1, 'a'), (1, 'b', 'x')], 'Key it by a tuple of them, in that order', id='three-labels'),
                pytest.param([(1, 'a'), None], 'Key it by a tuple of them, in that order', id='no-tuple'),
                pytest.param([(1, 'a'), ('x', 'b')], r"member 'period' .* \(int, str\)", id='a-member-of-two-types'),
                pytest.param([(1, 'a'), (2, 'b')], "that are not 'unit' labels", id='an-unlisted-tuple'),
            ],
        )
        def test_a_pandas_series_of_tuples_that_are_not_each_one_label_is_refused(self, keys, says):
            pd = pytest.importorskip('pandas')
            cap = pd.Series([1.0, 2.0], index=pd.Index(keys, tupleize_cols=False))
            with pytest.raises(sps.errors.DataError, match=says):
                sps.build(UNITS_SPEC, {**UNITS, 'cap': cap}).close()

        def test_a_dict_key_with_a_member_of_two_types_is_refused(self):
            """The refusal names the member and its types, where polars raised a TypeError."""
            with pytest.raises(sps.errors.DataError, match=r"member 'period' .* \(int, str\)"):
                sps.build(UNITS_SPEC, {**UNITS, 'cap': {(1, 'a'): 1.0, ('x', 'b'): 2.0}}).close()

        @pytest.mark.parametrize(
            'sources',
            [
                pytest.param({'plant': [(1, 'a'), (1, 'b')], 'cap': 3.0}, id='tuples-in-a-column'),
                pytest.param({'cap': pl.DataFrame({'unit': ['a'], 'value': [1.0]})}, id='a-column-that-is-no-struct'),
                pytest.param({'cap': pl.DataFrame({'plant': ['a'], 'value': [1.0]})}, id='no-column-for-the-dimension'),
            ],
        )
        def test_a_refusal_over_a_label_of_a_dimension_with_members_names_every_shape_it_is_read_in(self, sources):
            """Two refusals advised pl.struct alone, and one a column per member alone."""
            with pytest.raises(sps.errors.DataError, match=r'one column per member.*struct column.*tuple'):
                sps.build(UNITS_SPEC, {**UNITS, **sources}).close()

        def test_tuples_over_a_dimension_without_members_are_refused_as_tuples(self):
            """The refusal called one type more than one, and advised `.astype(str)` (#2443)."""
            with pytest.raises(sps.errors.DataError, match='holds tuples'):
                sps.build(UNITS_SPEC, {**UNITS, 'plant': [(1, 'a'), (1, 'b')], 'cap': 3.0}).close()

        def test_a_result_gives_a_tuple_per_label_in_pandas(self):
            pytest.importorskip('pandas')
            with sps.solve(UNITS_SPEC, {**UNITS, 'cap': 3.0}) as result:
                frame = result.to_pandas('x')
            assert list(frame['unit']) == [(1, 'a'), (1, 'b'), (2, 'a')], (
                'each label is one tuple of its members, period before plant, in label order'
            )

        def test_a_label_sweep_cuts_a_table_with_a_column_per_member(self):
            """The members are packed and the column the sweep cuts on stays beside them."""
            cap = pl.concat(
                [
                    MEMBERS_CAP.with_columns(case=pl.lit('low')),
                    MEMBERS_CAP.with_columns(pl.col('value') * 2, case=pl.lit('high')),
                ]
            )
            spec, sources = with_dimension(UNITS_SPEC, 'case', 'cap'), {**UNITS, 'case': ['low', 'high'], 'cap': cap}
            runs = sps.solve_over(spec, sources, sps.EachLabel('case'))
            assert runs.records['objective'].to_list() == pytest.approx([7.0, 14.0], rel=RTOL), 'low, then high'

        @pytest.mark.parametrize(
            'start_of',
            [
                pytest.param(lambda result: result, id='the-result'),
                pytest.param(lambda result: {'primal': {'x': result.primal('x')}}, id='its-polars-table'),
                pytest.param(_start_from_pandas, id='its-pandas-table'),
                pytest.param(lambda result: {'primal': {'x': TUPLE_CAP}}, id='a-dict-keyed-by-tuples'),
                pytest.param(lambda result: {'primal': {'x': MEMBERS_CAP}}, id='a-column-per-member'),
            ],
        )
        def test_a_window_on_a_member_cuts_a_start(self, start_of):
            """Every window took the start whole, and refused the units of the other windows."""
            sources = {**UNITS, 'cap': TUPLE_CAP}
            window = sps.EachWindow('period', horizon=1, lookahead=0)
            with sps.solve(UNITS_SPEC, sources, outputs=['basis']) as result:
                runs = sps.solve_over(UNITS_SPEC, sources, window, start=start_of(result))
            assert runs.records['objective'].to_list() == pytest.approx([3.0, 4.0], rel=RTOL), (
                'a start changes how each window begins, not where it ends'
            )

        def test_a_window_on_a_member_leaves_a_column_that_is_no_struct_to_the_check_of_one_solve(self):
            """The cut read a field off a column of strings, and polars raised."""
            cap = pl.DataFrame({'unit': ['a'], 'value': [1.0]})
            window = sps.EachWindow('period', horizon=1, lookahead=0)
            with pytest.raises(sps.errors.DataError, match="holds 'unit' as String"):
                sps.solve_over(UNITS_SPEC, {**UNITS, 'cap': cap}, window)

        def test_tidy_gives_a_struct_per_label(self):
            tables = sps.tidy(UNITS_SPEC, {**UNITS, 'cap': 3.0})
            assert tables['cap'].schema['unit'] == pl.Struct({'period': pl.Int64, 'plant': pl.String}), (
                'the struct holds one field per member, in the type of its labels'
            )

        @pytest.mark.parametrize(
            'cap',
            [
                pytest.param(STRUCT_CAP, id='a-struct-column'),
                pytest.param(TUPLE_CAP, id='a-dict-keyed-by-tuples'),
                pytest.param(MEMBERS_CAP, id='a-column-per-member'),
            ],
        )
        def test_a_parameter_over_a_dimension_with_members_is_cut_by_a_window_on_a_member(self, cap):
            """A window over period cuts a parameter over unit on its period field, so each window reads its own caps."""
            runs = sps.solve_over(UNITS_SPEC, {**UNITS, 'cap': cap}, sps.EachWindow('period', horizon=1, lookahead=0))
            assert runs.records['objective'].to_list() == pytest.approx([3.0, 4.0], rel=1e-9, abs=1e-9), (
                "period 1's caps of 1 and 2, then period 2's cap of 4"
            )


class TestEdgeCases:
    class TestADimensionWithMembers:
        """A dimension with members, whose labels are the tuples it lists."""

        def test_a_constant_summed_through_a_dimension_with_members_reads_zero_where_nothing_reaches(self):
            """The weights land on every bus a label reaches, a reads g1 alone, b both, and c the empty sum."""
            from tests.differential import differential

            spec = override(
                MEMBERS,
                [
                    {
                        'variables': {'x': {'dims': ['bus'], 'bounds': {'lower': 0, 'upper': 10}}},
                        'constraints': {
                            'under': {
                                'dims': ['bus'],
                                'expression': 'x <= sum(w, over=generator, by=connection[bus])',
                            }
                        },
                        'objective': {'expression': 'sum(x)'},
                    }
                ],
            )
            with differential(spec, _members_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(4.0, rel=1e-9, abs=1e-9), '1 at a and 3 at b'
                assert primal_by_coordinate(run.result, 'x', 'bus') == pytest.approx(
                    {'a': 1.0, 'b': 3.0, 'c': 0.0}, rel=1e-9, abs=1e-9
                ), 'each bus capped by the weights of the generators connected to it'

        def test_both_lanes_keep_the_tuples_a_where_on_a_dimension_with_members_lists(self):
            """The linopy lane reads a where on the members as the relational lane does, one column per listed tuple, rather than crashing (#1897)."""
            from tests.differential import differential

            spec = override(
                MEMBERS,
                [
                    {
                        'variables': {
                            'x': {
                                'dims': ['generator', 'bus'],
                                'where': 'connection[bus, generator]',
                                'bounds': {'lower': 0, 'upper': 1},
                            }
                        },
                        'constraints': {'balance': None},
                    },
                    {'objective': {'expression': 'sum(x)'}},
                ],
            )
            with differential(spec, _members_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(3.0, rel=1e-9, abs=1e-9), 'one column per listed tuple'
                assert primal_by_coordinate(run.result, 'x', 'bus', 'generator') == pytest.approx(
                    {('a', 'g1'): 1.0, ('b', 'g1'): 1.0, ('b', 'g2'): 1.0}, rel=1e-9, abs=1e-9
                ), 'each listed tuple at its bound, and no other'

        def test_two_tuples_whose_members_print_alike_are_two_labels(self):
            """A tuple's label is a struct of its members, so ('x, y', 'z') and ('x', 'y, z') are two labels."""
            spec = override(
                MEMBERS,
                [
                    {
                        'parameters': {'p_max': None, 'load': None, 'w': None},
                        'variables': {'p': None, 'x': {'dims': ['connection'], 'bounds': {'lower': 0, 'upper': 1}}},
                        'constraints': {'balance': None},
                        'objective': {'expression': 'sum(x)'},
                    }
                ],
            )
            sources = {
                'generator': ['z', 'y, z'],
                'bus': ['x, y', 'x'],
                'connection': pl.DataFrame({'generator': ['z', 'y, z'], 'bus': ['x, y', 'x']}),
            }
            with sps.solve(spec, sources) as result:
                assert result.objective == pytest.approx(2.0, rel=1e-9, abs=1e-9), 'one column per listed tuple'

    class TestALabelOfADimensionWithMembers:
        """A label of a dimension with members is a struct of its members, its fields in the order they sort in."""

        @pytest.mark.parametrize('unit', [pytest.param('us', id='microseconds'), pytest.param('ms', id='milliseconds')])
        def test_a_datetime_member_of_a_struct_is_read_in_microseconds(self, unit):
            """A field over a datetime member is read as a column over it is, so a millisecond timestamp matches its label."""
            first, second = datetime(2030, 1, 1), datetime(2030, 1, 2)
            units = pl.DataFrame({'period': [first, first, second], 'plant': ['a', 'b', 'a']})
            cap = units.select(
                pl.struct(pl.col('period').cast(pl.Datetime(unit)), 'plant').alias('unit'),
                value=pl.Series([1.0, 2.0, 4.0]),
            )
            spec = named_spec('dimension_tables_units_datetime')
            with sps.solve(spec, {'period': [first, second], 'plant': ['a', 'b'], 'unit': units, 'cap': cap}) as result:
                assert result.objective == pytest.approx(7.0, rel=1e-9, abs=1e-9), 'each timestamp caps its own unit'

        def test_a_parameter_with_no_rows_over_a_dimension_with_members_takes_the_struct_type(self):
            empty = pl.DataFrame({'unit': pl.Series([], dtype=pl.String), 'value': pl.Series([], dtype=pl.Float64)})
            spec = override(UNITS_SPEC, [{'parameters': {'cap': {'missing': 0}}}])
            with sps.solve(spec, {**UNITS, 'cap': empty}) as result:
                assert result.objective == 0.0, 'no row caps every unit at its missing value'

        def test_a_start_over_a_dimension_with_members_is_read(self):
            """A start reads each dimension's labels as they arrived, rather than a column its tuples do not have."""
            with sps.build(UNITS_SPEC, {**UNITS, 'cap': 3.0}) as model:
                first = model.solve()
                again = model.solve(start={'primal': {'x': first.primal('x')}})
                assert again.objective == pytest.approx(first.objective, rel=RTOL), (
                    'a start changes how the solve begins, not where it ends'
                )
