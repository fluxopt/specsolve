"""`cases:` on both lanes: a region's value at the coordinates it claims, its data, its divisors, and what a build skips."""

from __future__ import annotations

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from tests.helpers import RTOL, SPECS, by_coordinate, named_spec

CAPPED_BY_REGION = named_spec('cases_capped_by_region')
CARRIED_IN = named_spec('cases_carried_in')

#: ``CAPPED_BY_REGION`` with ``hi`` over a second dimension, summed over it inside the flagged region.
SUMMED = named_spec(
    'cases_capped_by_region',
    {
        'dimensions': {'g': {'dtype': 'str'}},
        'parameters': {'hi': {'dims': ['t', 'g'], 'missing': 0}},
        'expressions': {'cap': {'cases': {'flagged': {'expression': 'sum(hi, over=g)'}}}},
    },
)

SUMMED_ONTO_A_CONSTANT_SIDE = named_spec('cases_summed_onto_a_constant_side')

OUTAGE_FLOW = named_spec('cases_outage_flow')

#: A variable that exists where ``has_p`` holds, read both by a late region and outside it.
READ_INSIDE_AND_OUTSIDE = named_spec(
    'over_t',
    {
        'parameters': {'has_p': {'dims': ['t'], 'dtype': 'bool', 'missing': False}},
        'variables': {'x': {'where': 'has_p'}},
        'expressions': {'e': {'dims': ['t'], 'cases': {'late': {'when': 't >= 2', 'expression': 'x'}}, 'otherwise': 0}},
        'constraints': {'floor': {'dims': ['t'], 'expression': 'e + x >= 1'}},
    },
)

#: A region whose ``otherwise`` reads ``b``, which is ``missing: 0``.
OTHERWISE_MISSING_ZERO = named_spec(
    'over_t',
    {
        'parameters': {'a': {'dims': ['t']}, 'b': {'dims': ['t'], 'missing': 0}},
        'expressions': {
            'e': {'dims': ['t'], 'cases': {'flagged': {'when': 'a > 0', 'expression': 'a'}}, 'otherwise': 'b'}
        },
    },
)

#: The patch to ``cases_moved`` that makes ``e`` a cost alone, so it may divide.
COST_ALONE = {'expressions': {'e': {'cases': {'flagged': {'expression': 'cost'}}, 'otherwise': '2 * cost'}}}

#: The patch to ``cases_moved`` that reads ``e`` through a mapping, one row per ``f``.
THROUGH_A_MAPPING = {
    'dimensions': {'f': {'dtype': 'str'}},
    'mappings': {'f': {'t': {'dim': 't'}}},
    'variables': {'y': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 100}}},
    'constraints': {'c': {'dims': ['f'], 'expression': 'at(e, by=f[t]) + y >= 5'}},
    'objective': {'expression': 'sum(x) + sum(y)'},
}

#: The patch to ``cases_moved`` whose one nonzero case is a cost no step takes, read by one row per ``f`` or per ``t``.
NO_STEP_TAKES_IT = {
    'dimensions': {'f': {'dtype': 'str'}},
    'mappings': {'f': {'t': {'dim': 't', 'missing': 'absent'}}},
    'variables': {'y': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 100}}},
    'expressions': {'e': {'cases': {'flagged': {'when': 't >= 9', 'expression': 'cost'}}, 'otherwise': 0}},
    'objective': {'expression': 'sum(x) + sum(y)'},
}


def _row(expression: str) -> dict:
    """The patch to ``cases_moved`` whose one row reads *expression*."""
    return {'constraints': {'c': {'expression': expression}}}


def _moved_sources() -> dict:
    """The tables of ``cases_moved``: three steps, the first one flagged."""
    return {
        't': [1, 2, 3],
        'cost': pl.DataFrame({'t': [1, 2, 3], 'value': [1.0, 2.0, 3.0]}),
        'flag': pl.DataFrame({'t': [1], 'value': [1.0]}),
    }


def cases_tables(sources):
    """A dimension's labels as a Series and every parameter as a table, the shape both lanes take."""
    built = {}
    for name, value in sources.items():
        if not isinstance(value, list):
            built[name] = pl.DataFrame(value)
            continue
        dtype = pl.Int64 if isinstance(value[0], int) else pl.String
        built[name] = pl.Series(name, value, dtype=dtype)
    return built


def _capped_sources(**replaced) -> dict:
    """``CAPPED_BY_REGION``'s data: steps 0 and 2 flagged, and ``hi`` only at them, with *replaced* in its place."""
    return {
        't': [0, 1, 2, 3],
        'flag': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [True, False, True, False]}),
        'hi': pl.DataFrame({'t': [0, 2], 'value': [40.0, 60.0]}),
        'cost': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [1.0, 1.0, 1.0, 1.0]}),
    } | replaced


def _summed_sources(**replaced) -> dict:
    """``SUMMED``'s data: steps 0 and 2 flagged, and ``hi`` at both units of each, with *replaced* in its place."""
    return (
        _capped_sources(
            hi=pl.DataFrame({'t': [0, 0, 2, 2], 'g': ['u', 'v', 'u', 'v'], 'value': [30.0, 10.0, 30.0, 30.0]}),
            g=['u', 'v'],
        )
        | replaced
    )


def _divided_by_rate(missing: float) -> dict:
    """``CAPPED_BY_REGION`` with the flagged region's ``hi`` divided by ``rate``, which reads *missing* where it has no row."""
    return named_spec(
        'cases_capped_by_region',
        {
            'parameters': {'rate': {'dims': ['t'], 'missing': missing}},
            'expressions': {'cap': {'cases': {'flagged': {'expression': 'hi / rate'}}}},
        },
    )


#: A cap that is ``hi`` where ``flag_all`` holds and 5 elsewhere, ``flag_all`` reading no dimension.
EVERYWHERE_OR_NOWHERE = named_spec(
    'cases_capped_by_region',
    {
        'parameters': {'flag_all': {'dims': [], 'dtype': 'bool'}},
        'expressions': {
            'cap': {
                'dims': ['t'],
                'cases': {'flagged': {'when': 'flag_all', 'expression': 'hi'}},
                'otherwise': 5,
            }
        },
    },
)


def _carried_sources(switchable, before):
    return cases_tables(
        {
            't': [0, 1, 2, 3],
            'g': ['base', 'peak'],
            'switchable': {'g': ['base', 'peak'], 'value': switchable},
            'before': {'g': ['base', 'peak'], 'value': before},
            'cap': {'g': ['base', 'peak'], 'value': [80.0, 60.0]},
            'step': {'g': ['base', 'peak'], 'value': [40.0, 35.0]},
            'first_step': {'g': ['base', 'peak'], 'value': [70.0, 55.0]},
            'cost': {'g': ['base', 'peak'], 'value': [12.0, 45.0]},
            'load': {'t': [0, 1, 2, 3], 'value': [90.0, 60.0, 60.0, 60.0]},
        }
    )


class TestContract:
    class TestWhatARegionClaimsAndReads:
        """A region is asked for data only at the coordinates it claims."""

        def test_each_region_carries_the_coordinates_it_claims(self):
            from tests.differential import differential

            sources = cases_tables(
                {
                    't': [0, 1, 2, 3],
                    'flag': {'t': [0, 1, 2, 3], 'value': [True, False, True, False]},
                    'hi': {'t': [0, 2], 'value': [40.0, 60.0]},
                    'cost': {'t': [0, 1, 2, 3], 'value': [1.0, 1.0, 1.0, 1.0]},
                }
            )
            with differential(CAPPED_BY_REGION, sources, lp=True, outputs=frozenset({'activity'})) as run:
                assert run.oracle == pytest.approx(110.0, rel=RTOL), 'the flagged steps cap at 40 and 60, the rest at 5'
                caps = run.result.activity('under_cap').sort('t')
                assert list(caps.get_column('value')) == [40.0, 5.0, 60.0, 5.0], (
                    'a region reaches its own coordinates and the otherwise carries the rest, in t order'
                )

        def test_a_region_that_claims_no_coordinate_does_not_unmake_the_row(self):
            """The `otherwise` shifts with no `edge=`, so it is empty at t == 0, where the other regions carry each unit."""
            from tests.differential import differential

            with differential(
                CARRIED_IN, _carried_sources([False, True], [1.0, 0.0]), outputs=frozenset({'activity'})
            ) as run:
                rows = run.result.activity('ramp')
                assert rows.height == 8, 'every (t, g) coordinate has a ramp row, the first position included'
                assert sorted(set(rows.get_column('t'))) == [0, 1, 2, 3], 't == 0 is built like any other position'
                assert int((run.model.constraints['ramp'].labels == -1).sum()) == 0, (
                    'the linopy lane leaves no ramp row absent either'
                )

        @pytest.mark.parametrize(
            'hi',
            [
                pytest.param(pl.DataFrame({'t': [0, 2], 'value': [40.0, 60.0]}), id='every-flagged-step-has-a-cap'),
                pytest.param(
                    pl.DataFrame({'t': [0, 1, 2, 3], 'value': [40.0, 9.0, 60.0, 9.0]}),
                    id='a-cap-outside-the-region-is-spare',
                ),
            ],
        )
        def test_a_constant_side_is_asked_for_data_only_where_its_region_applies(self, hi):
            """hi is the flagged region's cap, so it answers for that region and is never asked about the rest."""
            from tests.differential import differential

            with differential(CAPPED_BY_REGION, _capped_sources(hi=hi)) as run:
                assert run.result.objective == pytest.approx(110.0, rel=1e-9, abs=1e-9), (
                    'the flagged steps cap at 40 and 60, the rest at 5'
                )

        def test_one_parameter_answering_for_two_regions(self):
            """hi caps the flagged steps and, doubled, the rest, which is one name owed two answers."""
            from tests.differential import differential

            spec = override(
                CAPPED_BY_REGION,
                [
                    {
                        'expressions': {
                            'cap': {
                                'dims': ['t'],
                                'cases': {
                                    'flagged': {'when': 'flag', 'expression': 'hi'},
                                    'unflagged': {'when': 'not flag', 'expression': 'hi * 2'},
                                },
                                'otherwise': 0,
                            }
                        }
                    }
                ],
            )
            hi = pl.DataFrame({'t': [0, 1, 2, 3], 'value': [40.0, 10.0, 60.0, 20.0]})
            with differential(spec, _capped_sources(hi=hi)) as run:
                assert run.result.objective == pytest.approx(160.0, rel=1e-9, abs=1e-9), (
                    'hi caps the flagged steps and twice hi the rest'
                )

        def test_a_divisor_inside_a_region_that_a_missing_row_makes_zero_is_refused_at_load(self):
            """missing: 0 under a divisor is refused by mathspec before any data arrives, region or not."""
            with pytest.raises(
                sps.errors.SchemaError, match="the divisor contains 'rate', which is declared missing: 0"
            ):
                sps.build(_divided_by_rate(0), _capped_sources()).close()

        @pytest.mark.parametrize(
            ('switchable', 'before', 'objective'),
            [
                pytest.param([False, True], [1.0, 0.0], 4890.0, id='peak-starts-cold'),
                pytest.param([True, True], [0.0, 0.0], 3900.0, id='base-becomes-switchable'),
            ],
        )
        def test_a_region_is_read_and_its_own_data_decides_the_answer(self, switchable, before, objective):
            """`boundary` gives a unit that was off before the first snapshot its first_step, so a cold peak starts at 55, and base, once never_off no longer claims it, at 70 rather than its step of 40."""
            from tests.differential import differential

            with differential(CARRIED_IN, _carried_sources(switchable, before)) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'a unit that was off before the first snapshot starts at its first_step'
                )


class TestRefusals:
    class TestWhatARegionClaimsAndReads:
        """A region is asked for data only at the coordinates it claims."""

        def test_a_read_through_a_cased_divisor_whose_otherwise_is_missing_zero_is_refused_at_load(self):
            """`b` answers where `a` is not positive and is `missing: 0`, so a read of `x / e` is refused at load."""
            sources = {
                't': [1, 2, 3],
                'a': pl.DataFrame({'t': [1, 2, 3], 'value': [2.0, -1.0, -1.0]}),
                'b': pl.DataFrame({'t': [2], 'value': [4.0]}),
            }
            with (
                sps.solve(OTHERWISE_MISSING_ZERO, sources) as result,
                pytest.raises(sps.errors.SchemaError, match="the divisor contains 'b', which is declared missing: 0"),
            ):
                result.evaluate('x / e')


class TestEdgeCases:
    class TestWhatARegionClaimsAndReads:
        """A region is asked for data only at the coordinates it claims."""

        def test_a_region_binding_tighter_makes_the_model_infeasible_on_both_lanes(self):
            """`boundary` holds a unit that was already on to `step`, so neither lane, asked alone, can meet the load."""
            from tests.oracle import specsolve_linopy

            sources = _carried_sources([False, True], [1.0, 1.0])
            path = SPECS / 'cases_carried_in.yaml'

            relational = sps.solve(path, sources, solver_name='highs').objective
            linopy_lane = specsolve_linopy.build(path, dict(sources))
            linopy_lane.solve(solver_name='highs', output_flag=False)

            assert relational != relational, 'the relational lane reports no objective — peak is pinned to step 35'
            assert linopy_lane.objective.value != linopy_lane.objective.value, (
                'and the linopy lane reaches the same infeasibility'
            )

        @pytest.mark.parametrize(
            ('patch', 'objective'),
            [
                pytest.param({}, 8.0, id='shift'),
                pytest.param(_row('shift(e, along=t, offset=-1) >= 5'), 5.0, id='shift-forward'),
                pytest.param(_row("shift(e, along=t, offset=1, edge='wrap') >= 5"), 10.0, id='shift-wrapped'),
                pytest.param(_row('shift(e, along=t, offset=1, edge=0) + x >= 5'), 8.0, id='shift-filled'),
                pytest.param(
                    _row('shift(shift(e, along=t, offset=1), along=t, offset=1) >= 5'), 5.0, id='shift-of-a-shift'
                ),
                pytest.param(THROUGH_A_MAPPING, 8.0, id='lookup'),
                pytest.param(
                    COST_ALONE | _row("x >= 60 / shift(e, along=t, offset=1, edge='wrap')"),
                    85.0,
                    id='divided-by-a-shift',
                ),
                pytest.param(
                    COST_ALONE | _row('x >= 60 / shift(e, along=t, offset=1, edge=3)'),
                    95.0,
                    id='divided-by-a-filled-shift',
                ),
                pytest.param(
                    COST_ALONE | _row('x >= 60 / sum_back(e, along=t, window=2)'), 78.0, id='divided-by-a-window'
                ),
            ],
        )
        def test_a_region_moves_with_the_expression_read_elsewhere(self, patch: dict, objective: float) -> None:
            """A moved `otherwise` was still asked for at the steps it stood at before, a refusal, or a wrong sum in a divisor (#2440)."""
            from tests.differential import differential

            sources = _moved_sources()
            if patch is THROUGH_A_MAPPING:
                sources |= {'f': ['p', 'q', 'r'], 'f.t': pl.DataFrame({'f': ['p', 'q', 'r'], 't': [1, 2, 2]})}
            with differential(named_spec('cases_moved', patch), sources, lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'step 1 reads `x` or its cost alone, and steps 2 and 3 what `otherwise` says'
                )

        def test_a_step_a_filled_shift_vacates_is_in_the_region_of_every_unit(self) -> None:
            """No step of `b` is flagged, so the flagged case has no row there to move, and still reads the edge of 3 (#2440)."""
            from tests.differential import differential

            wide = {
                'dimensions': {'g': {'dtype': 'str'}},
                'parameters': {'flag': {'dims': ['g', 't']}},
                'variables': {'x': {'dims': ['g', 't']}},
                'constraints': {'c': {'dims': ['g', 't']}},
            }
            row = _row('x >= 60 / shift(e, along=t, offset=1, edge=3)')
            spec = override(
                named_spec('cases_moved', wide | {'expressions': {'e': {'dims': ['g', 't']}}}), [COST_ALONE, row]
            )
            sources = {
                't': [1, 2, 3],
                'g': ['a', 'b'],
                'cost': pl.DataFrame({'t': [1, 2, 3], 'value': [1.0, 2.0, 3.0]}),
                'flag': pl.DataFrame({'g': ['a'], 't': [1], 'value': [1.0]}),
            }
            with differential(spec, sources, lp=True) as run:
                assert by_coordinate(run.result.primal('x')) == pytest.approx(
                    {
                        ('a', '1'): 20.0,
                        ('a', '2'): 60.0,
                        ('a', '3'): 15.0,
                        ('b', '1'): 20.0,
                        ('b', '2'): 30.0,
                        ('b', '3'): 15.0,
                    },
                    rel=1e-9,
                    abs=1e-9,
                ), 'step 1 divides by the edge, and only a is at its bare cost at step 2'

        def test_a_shifted_region_whose_condition_reads_no_dimension_claims_no_step(self) -> None:
            """One step is flagged and not two, so the counted case holds nowhere and `otherwise` is read at every step (#2440)."""
            from tests.differential import differential

            counted = {
                'expressions': {
                    'e': {
                        'cases': {'flagged': {'when': 'count(flag, over=t) == 2', 'expression': 'x + cost'}},
                        'otherwise': 'x',
                    }
                }
            }
            with differential(named_spec('cases_moved', counted), _moved_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'x is 5 at steps 1 and 2'

        def test_a_shifted_divisor_that_is_zero_outside_its_region_is_refused_on_both_lanes(self) -> None:
            """The one term is `cost` at the flagged step; elsewhere the divisor is the `otherwise` of 0, not a missing row (#2440)."""
            from tests.differential import both_lanes_refuse

            zero = {'expressions': {'e': {'cases': {'flagged': {'expression': 'cost'}}, 'otherwise': 0}}}
            row = _row("x >= 60 / shift(e, along=t, offset=1, edge='wrap')")
            both_lanes_refuse(named_spec('cases_moved', zero, row), _moved_sources(), match='not finite')

        @pytest.mark.parametrize(
            ('dims', 'expression', 'value', 'rows', 'objective'),
            [
                pytest.param('t', 'x >= shift(e, along=t, offset=1, edge=3)', 'cost', 3, 3.0, id='shift-filled'),
                pytest.param(
                    't',
                    'x >= shift(shift(e, along=t, offset=1, edge=3), along=t, offset=1, edge=2)',
                    'cost',
                    3,
                    5.0,
                    id='shift-of-a-shift',
                ),
                pytest.param('f', 'y >= at(e, by=f[t], missing=3)', 'cost', 2, 3.0, id='lookup-filled'),
                pytest.param('t', 'x >= 4 + shift(e, along=t, offset=1)', 'x', 2, 8.0, id='shift-that-drops-the-row'),
                pytest.param('f', 'y >= 4 + at(e, by=f[t])', 'x', 1, 4.0, id='lookup-that-drops-the-row'),
            ],
        )
        def test_an_expression_worth_zero_everywhere_still_has_an_edge(
            self, dims: str, expression: str, value: str, rows: int, objective: float
        ) -> None:
            """With no term to write it on, the edge was read as 0 and a row with nothing to read was kept (#2461)."""
            from tests.differential import differential

            read = {
                'expressions': {'e': {'cases': {'flagged': {'expression': value}}}},
                'constraints': {'c': {'dims': [dims], 'expression': expression}},
            }
            spec = named_spec('cases_moved', NO_STEP_TAKES_IT, read)
            sources = _moved_sources() | {'f': ['p', 'q'], 'f.t': pl.DataFrame({'f': ['p'], 't': [1]})}
            with differential(spec, sources, lp=True) as run:
                assert run.relational.metrics().rows == rows, (
                    'a row that reads past the edge is built only under a fill'
                )
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'only the edge, or the 4 beside it, is asked for'
                )

        def test_a_shifted_divisor_that_is_zero_at_every_step_is_refused_on_both_lanes(self) -> None:
            """No step takes the case, so the divisor is the `otherwise` of 0 at each and no row of `cost` is missing (#2461)."""
            from tests.differential import both_lanes_refuse

            row = _row("x >= 60 / shift(e, along=t, offset=1, edge='wrap')")
            sources = _moved_sources() | {'f': ['p'], 'f.t': pl.DataFrame({'f': ['p'], 't': [1]})}
            both_lanes_refuse(named_spec('cases_moved', NO_STEP_TAKES_IT, row), sources, match='not finite')

        def test_a_region_that_claims_nothing_does_not_unmake_the_row(self):
            """Under a true scalar condition the `otherwise` claims nothing, so its bare `shift` may restrict nothing."""
            from tests.differential import differential

            spec = named_spec(
                'cases_carried_in',
                {
                    'parameters': {'everywhere': {'dims': [], 'dtype': 'bool'}},
                    'expressions': {
                        'carried': {
                            'cases': {
                                'never_off': None,
                                'boundary': None,
                                'always': {'when': 'everywhere', 'expression': 1},
                            }
                        }
                    },
                },
            )
            sources = _carried_sources([False, True], [1.0, 0.0]) | cases_tables({'everywhere': {'value': [True]}})
            sources['load'] = cases_tables({'load': {'t': [0, 1, 2, 3], 'value': [70.0, 60.0, 60.0, 60.0]}})['load']
            with differential(spec, sources, outputs=frozenset({'activity'})) as run:
                rows = run.result.activity('ramp')
                assert rows.height == 8, 'every (t, g) coordinate has a ramp row, the first position included'
                assert int((run.model.constraints['ramp'].labels == -1).sum()) == 0, (
                    'the linopy lane leaves no ramp row absent either'
                )
                assert run.oracle == pytest.approx(3990.0, rel=RTOL), (
                    'carried is 1 everywhere, so the first position is pinned to step rather than first_step'
                )

        def test_a_missing_row_inside_the_region_reads_as_zero(self):
            """hi is missing: 0, so the flagged step it has no row at, t=2, caps at 0 on both lanes."""
            from tests.differential import differential

            hi = pl.DataFrame({'t': [0], 'value': [40.0]})
            with differential(CAPPED_BY_REGION, _capped_sources(hi=hi)) as run:
                assert run.result.objective == pytest.approx(50.0, rel=1e-9, abs=1e-9), (
                    'the flagged step with no row of hi caps at 0'
                )

        @pytest.mark.parametrize(
            ('flag_all', 'objective'),
            [
                pytest.param(True, 130.0, id='a-region-that-is-everywhere'),
                pytest.param(False, 20.0, id='a-region-that-is-nowhere'),
            ],
        )
        def test_a_region_whose_condition_reads_no_dimension(self, flag_all, objective):
            """A scalar when names no coordinate set to cut the region down by: true, the region takes every step and hi caps each; false, it takes nothing and the otherwise 5 caps every step."""
            from tests.differential import differential

            sources = _capped_sources(
                hi=pl.DataFrame({'t': [0, 1, 2, 3], 'value': [40.0, 10.0, 60.0, 20.0]}),
                flag_all=pl.DataFrame({'value': [flag_all]}),
            )
            with differential(EVERYWHERE_OR_NOWHERE, sources) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the region takes every step or none'
                )

        @pytest.mark.parametrize(
            ('rate', 'objective'),
            [
                pytest.param({'t': [0, 2], 'value': [2.0, 2.0]}, 60.0, id='every-flagged-step-has-a-rate'),
                pytest.param({'t': [0], 'value': [2.0]}, 90.0, id='a-flagged-step-without-a-rate'),
            ],
        )
        def test_a_divisor_inside_a_region_reads_its_declared_value_where_it_has_no_row(self, rate, objective):
            """rate is missing: 1, so the steps outside the region owe it nothing, the flagged steps cap at hi / 2, and t=2, flagged with no rate, divides by the declared 1."""
            from tests.differential import differential

            with differential(_divided_by_rate(1), _capped_sources(rate=pl.DataFrame(rate))) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the flagged steps cap at hi over rate, and over 1 where rate has no row'
                )

        def test_a_region_narrows_what_a_summed_constant_side_owes(self):
            """hi owes two coordinates per flagged step and none for the rest; the flagged steps cap at 30+10 and 30+30."""
            from tests.differential import differential

            with differential(SUMMED, _summed_sources()) as run:
                assert run.result.objective == pytest.approx(110.0, rel=1e-9, abs=1e-9), (
                    'the flagged steps cap at 30+10 and 30+30, the rest at 5'
                )

        def test_a_gap_the_summed_region_reads_is_one_term_fewer(self):
            """A missing row under the sum inside the region adds 0, so step 2 loses v's 30 and caps at 30 (#1465)."""
            from tests.differential import differential

            hi = pl.DataFrame({'t': [0, 0, 2], 'g': ['u', 'v', 'u'], 'value': [30.0, 10.0, 30.0]})
            with differential(SUMMED, _summed_sources(hi=hi)) as run:
                assert run.result.objective == pytest.approx(80.0, rel=1e-9, abs=1e-9), (
                    'step 2 loses the 30 of v and caps at 30'
                )

        def test_a_cased_quantity_summed_onto_a_constant_side_builds(self):
            """A region's claim survives the reduction that keeps the dimensions it reads; k=a caps at 5+6 and k=b at 3+4."""
            from tests.differential import differential

            sources = {
                'k': ['a', 'b'],
                't': [0, 1],
                'hi': pl.DataFrame({'k': ['a', 'a', 'b', 'b'], 't': [0, 1, 0, 1], 'value': [5.0, 6.0, 7.0, 8.0]}),
                'lo': pl.DataFrame({'k': ['a', 'a', 'b', 'b'], 't': [0, 1, 0, 1], 'value': [1.0, 2.0, 3.0, 4.0]}),
            }
            with differential(SUMMED_ONTO_A_CONSTANT_SIDE, sources) as run:
                assert run.result.objective == pytest.approx(18.0, rel=1e-9, abs=1e-9), 'k=a caps at 5+6 and k=b at 3+4'

        def test_a_region_worth_zero_read_through_a_pullback_owes_nothing(self):
            """The otherwise 0 adds nothing anywhere, so no row is short of it; a out puts half its flow on b, and s_a at 10 leaves s_b 5."""
            from tests.differential import differential

            sources = {
                'line': ['a', 'b'],
                'outage': ['out_a'],
                'outage.line': pl.DataFrame({'outage': ['out_a'], 'line': ['a']}),
                'active': pl.DataFrame({'line': ['a', 'b'], 'value': [True, True]}),
                'share': pl.DataFrame({'line': ['a', 'b'], 'outage': ['out_a', 'out_a'], 'value': [0.0, 0.5]}),
                'cap': pl.DataFrame({'line': ['a', 'b'], 'value': [10.0, 10.0]}),
            }
            with differential(OUTAGE_FLOW, sources) as run:
                assert run.result.objective == pytest.approx(15.0, rel=1e-9, abs=1e-9), 's_a at 10 leaves s_b 5'

        def test_a_variable_read_inside_a_region_and_outside_it_is_absent_where_it_is(self):
            """At t=0 x is absent, so the row x + x >= 1 is too; the region's x admits t=0 only because the region does not claim it (#2323)."""
            from tests.differential import differential

            sources = {
                't': [0, 1, 2, 3],
                'has_p': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [False, True, True, True]}),
            }
            with differential(READ_INSIDE_AND_OUTSIDE, sources) as run:
                assert run.result.objective == pytest.approx(2.0, rel=1e-9, abs=1e-9), (
                    'x is 1 at t=1 and 0.5 at t=2 and t=3'
                )

    class TestWhatABuildSkips:
        """A region that claims no coordinate builds no term, and one the data settles is not read."""

        @pytest.mark.parametrize(
            'solved',
            [
                pytest.param(True, id='an-expression-read-from-a-solve'),
                pytest.param(False, id='a-calculation-evaluated-without-a-solve'),
            ],
        )
        def test_a_read_keeps_the_dimension_only_a_region_that_claims_nothing_spans(self, solved):
            """`flat` claims every step, so `otherwise`, the one region over `g`, claims none, and a read still has `g`."""
            solve = {
                'variables': {'x': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': 10}}},
                'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
                'expressions': {'e': {'otherwise': 'x'}},
            }
            spec = named_spec('cases_claims_nothing', solve if solved else {})
            sources = cases_tables(
                {
                    'g': ['a', 'b'],
                    't': [7],
                    'on': {'t': [7], 'value': [True]},
                    'w': {'t': [7, 7], 'g': ['a', 'b'], 'value': [1.0, 2.0]},
                }
            )
            read = sps.solve(spec, sources).evaluate('e') if solved else sps.evaluate(spec, sources, 'e')
            assert read.columns == ['g', 't', 'value'], (
                '`e` is declared over `g` and `t`, whichever region claims a coordinate'
            )
            assert by_coordinate(read) == pytest.approx({('a', '7'): 0.5, ('b', '7'): 0.5}, rel=1e-9, abs=1e-9), (
                '`flat` is worth 0.5 at each of the two units'
            )
