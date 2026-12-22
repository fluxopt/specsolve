"""shift over ``examples/storage.yaml``, whose battery recurrence both lanes have to couple alike, and over small models.

The small models hold an edge, a per-entity or per-group offset, a shift over a parameter or a shift, and each refusal.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from mathspec import override, rename

import specsolve as sps
from tests.helpers import EXAMPLES_DIR, by_coordinate, in_coordinate_order, named_spec
from tests.models import DISPATCH_SPEC

STORAGE_YAML = EXAMPLES_DIR / 'storage.yaml'


def storage_inputs():
    """A load that peaks above the fleet's capacity, so the battery is required and soc is coupled."""
    from tests.oracle import pd

    n_s = 48
    p_max = pd.Series({'wind': 80.0, 'gas': 70.0})
    cost = pd.Series({'wind': 1.0, 'gas': 40.0})
    t = np.arange(n_s)
    load = pd.Series(
        (110 + 60 * np.sin(2 * np.pi * t / 24)).round(3),  # peaks above the fleet's 150
        index=pd.RangeIndex(n_s, name='snapshot'),
    )
    return {
        'p_max': p_max,
        'cost': cost,
        'load': load,
        'snapshot': pd.RangeIndex(n_s, name='snapshot'),
        'generator': pd.Index(p_max.index, name='generator'),
    }


def _soc_trace(result):
    """(soc, prev-contribution inputs) as plain arrays, sorted by snapshot."""
    return tuple(
        result.to_pandas(name).set_index('snapshot')['value'].sort_index().to_numpy()
        for name in ('soc', 'charge', 'discharge')
    )


def _storage_variant(replacement: str) -> str:
    """``examples/storage.yaml`` with its wrap respelled as *replacement*."""
    original = STORAGE_YAML.read_text()
    wrap = "shift(soc, along=snapshot, offset=1, edge='wrap')"
    assert wrap in original, 'examples/storage.yaml no longer spells the wrap this file rewrites'
    return original.replace(wrap, replacement)


def _dimmed(storage_inputs: dict) -> dict:
    """The storage instance with its load eased, so an acyclic battery stays feasible."""
    return {**storage_inputs, 'load': (storage_inputs['load'] * 0.93).round(3)}


RAMP_SPEC = override(
    DISPATCH_SPEC,
    [
        {
            'parameters': {'ramp_max': {'dims': ['generator']}},
            'constraints': {
                'ramp_up': {
                    'dims': ['snapshot', 'generator'],
                    'where': 'snapshot > 0',
                    'expression': 'p - shift(p, along=snapshot, offset=1) <= ramp_max',
                }
            },
        }
    ],
)

ZERO_EDGE = named_spec(
    'shift_narrowed_operand',
    {'constraints': {'link': {'dims': ['t'], 'expression': 'take <= shift(level, along=t, offset=1, edge=0)'}}},
)

#: ``take`` capped by ``level`` a per-entity ``steps`` back, ``level`` absent where ``usable`` is not positive.
BY_PARAMETER = named_spec(
    'shift_per_entity', {'parameters': {'usable': {'dims': ['t']}}, 'variables': {'level': {'where': 'usable > 0'}}}
)

#: ``take`` capped by ``level`` one step back within its season, ``level`` absent where ``usable`` is not positive.
IN_GROUPS = named_spec(
    'shift_narrowed_operand',
    {
        'dimensions': {'season': {'dtype': 'str'}},
        'mappings': {'t': {'season': {'dim': 'season'}}},
        'constraints': {
            'link': {
                'dims': ['t'],
                'expression': 'take <= shift(level, along=t, offset=1, edge=0, within=t[season])',
            }
        },
    },
)

#: ``x`` capped by an efficiency a per-entity lead back, the edge filled with one.
BY_PARAMETER_CONSTANT = named_spec(
    'over_g_t',
    {
        'parameters': {'lead': {'dims': ['g'], 'dtype': 'int'}, 'eff': {'dims': ['g', 't']}},
        'constraints': {
            'link': {'dims': ['g', 't'], 'expression': 'x * shift(eff, along=t, offset=lead, edge=1) <= 10'}
        },
        'objective': {'sense': 'maximize'},
    },
)

#: ``x`` reads ``v`` a lead back that is given per entity and per season.
PER_ENTITY_AND_PER_GROUP = named_spec(
    'over_g_t',
    {
        'dimensions': {'season': {'dtype': 'str'}},
        'mappings': {'t': {'season': {'dim': 'season'}}},
        'parameters': {'lead': {'dims': ['g', 'season'], 'dtype': 'int'}, 'v': {'dims': ['g', 't']}},
        'constraints': {
            'reads': {
                'dims': ['g', 't'],
                'expression': 'x == shift(v, along=t, offset=lead, within=t[season], edge=0)',
            }
        },
    },
)

#: ``take`` capped by ``level`` a number of ``steps`` back that has no row for ``b``.
ABSENT_OFFSET = named_spec('shift_per_entity', {'parameters': {'steps': {'missing': 'absent'}}})

#: The patch to ``shift_per_entity`` that gives a per-entity offset saying nothing of the positions it vacates.
NAMED_OFFSET_WITH_NO_EDGE = {'constraints': {'link': {'expression': 'take <= shift(level, along=t, offset=steps)'}}}

#: ``x`` under a row over the parameter ``dt`` that a test writes.
REINDEXED = named_spec('over_t', {'parameters': {'dt': {'dims': ['t']}}, 'objective': {'sense': 'maximize'}})

#: A model that declares a dimension called ``wrap``, under a row a test writes.
A_DIMENSION_CALLED_WRAP = named_spec(
    'over_t', {'dimensions': {'wrap': {'dtype': 'str'}}, 'variables': {'x': {'dims': ['t', 'wrap']}}}
)

#: The patch to :data:`REINDEXED` that caps ``x`` by a bare shift of the parameter ``dt``.
OVER_DATA = {'constraints': {'c': {'dims': ['t'], 'expression': 'x <= shift(dt, along=t, offset=1)'}}}

#: The refusal of a bare shift over data, whole.
BARE_SHIFT_REFUSAL = (
    "Constraint 'c': shift() over an expression with no variable leaves the vacated positions with no value. "
    'Write which you mean:\n'
    "  shift(x, along=d, offset=n, edge='wrap')   the dimension really is cyclic\n"
    '  shift(x, along=d, offset=n, edge=0)        the vacated positions contribute zero\n'
    '  ...and a where: excluding them        the vacated rows should not exist at all\n'
    'A where: alone does not remove this refusal, and edge=0 alone keeps a row whose bound is that zero.'
)

#: ``x`` over two dimensions under a row of nested shifts a test writes.
NESTED = named_spec(
    'over_g_t',
    {
        'dimensions': {'g': {'ordered': True}},
        'parameters': {'c': {'dims': ['g']}},
        'variables': {'x': {'bounds': {'upper': 5}}},
        'objective': {'sense': 'maximize', 'expression': 'sum(x * c)'},
    },
)

PER_GROUP_OFFSET_VARIABLE = named_spec('shift_per_group')

#: ``take`` capped by ``cap`` a lead back given per period.
PER_GROUP_OFFSET = named_spec(
    'shift_per_group',
    {'constraints': {'link': {'expression': 'take <= shift(cap, along=t, offset=lead, within=t[period], edge=0)'}}},
)

#: Orders ``x`` that arrive a per-entity lead time later, under a row a test writes.
PER_ENTITY_OFFSET = named_spec(
    'over_g_t', {'parameters': {'lead': {'dims': ['g'], 'dtype': 'int'}, 'demand': {'dims': ['g', 't']}}}
)


def reindexed_sources() -> dict[str, object]:
    """``dt`` of 5, 6 and 7 over three steps."""
    return {'t': [0, 1, 2], 'dt': pl.DataFrame({'t': [0, 1, 2], 'value': [5.0, 6.0, 7.0]})}


class TestContract:
    class TestWhatAShiftReadsWhereItHasNoPredecessor:
        """What a shift reads where it has no predecessor: nothing, the far end, or a fill."""

        def test_a_wrapping_edge_is_cyclic_on_both_lanes(self):
            """`edge='wrap'` closes the recurrence, so `soc[0]` reads the last label."""
            from tests.differential import differential

            data = storage_inputs()

            with differential(STORAGE_YAML, data, lp=True) as run:
                assert float(run.model.solution['discharge'].max()) > 1e-3, (
                    'the battery must actually cycle for the model to be feasible'
                )

                soc, charge, discharge = _soc_trace(run.result)
                assert np.allclose(soc, np.roll(soc, 1) + 0.9 * charge - discharge, atol=1e-6)

        def test_shift_drops_the_row_it_has_no_predecessor_for_on_both_lanes(self):
            """``soc[0]`` has no predecessor, so it is absent there and the ``t=0`` row is not built (#289)."""
            from tests.differential import differential

            acyclic = _storage_variant('shift(soc, along=snapshot, offset=1)')
            with differential(acyclic, _dimmed(storage_inputs())) as run:
                soc, charge, discharge = _soc_trace(run.result)
                assert np.allclose(soc[1:], soc[:-1] + 0.9 * charge[1:] - discharge[1:], atol=1e-6), (
                    'the recurrence holds from the second snapshot on'
                )
                assert run.model.constraints['soc_balance'].labels.values[0] == -1, (
                    't=0 is governed by its own bounds alone, so no row is built for it'
                )

        def test_shift_semantics_are_positional_not_lexicographic(self):
            """String labels sort t0, t1, t10, and both lanes couple the declared neighbours instead."""
            from tests.differential import differential
            from tests.oracle import pd

            labels = pd.Index([f't{i}' for i in range(len(storage_inputs()['snapshot']))], name='snapshot')
            assert list(labels.sort_values()) != list(labels), 'the fixture is only a fixture if sorted != positional'
            data = {**storage_inputs(), 'load': storage_inputs()['load'].set_axis(labels), 'snapshot': labels}

            original = STORAGE_YAML.read_text()
            assert 'dtype: int' in original
            with differential(original.replace('dtype: int', 'dtype: str'), data):
                pass  # agreement on the objective is the whole assertion

        def test_a_where_on_dimension_coordinates_means_the_same_on_both_lanes(self):
            """`where: "snapshot > 0"` means the same on both lanes: a ramp that skips the first snapshot."""
            from tests.differential import differential
            from tests.oracle import pd

            n_s = 12
            rng = np.random.default_rng(11)
            data = {
                'p_max': pd.Series({'wind': 80.0, 'gas': 200.0}),
                'cost': pd.Series({'wind': 1.0, 'gas': 40.0}),
                'ramp_max': pd.Series({'wind': 100.0, 'gas': 25.0}),  # binding on gas
                'load': pd.Series(
                    (rng.uniform(0.3, 0.9, n_s) * 200.0).round(3),
                    index=pd.RangeIndex(n_s, name='snapshot'),
                ),
            }
            data |= {'snapshot': pd.RangeIndex(n_s, name='snapshot'), 'generator': ['wind', 'gas']}

            with differential(RAMP_SPEC, data) as run:
                active = int((run.model.constraints['ramp_up'].labels != -1).sum())
                assert active == (n_s - 1) * 2, (
                    'the condition must bite: the first snapshot is dropped per generator, and an absent row on '
                    'the linopy lane carries label -1'
                )

        def test_a_zero_edge_fills_the_boundary_and_not_an_absence_already_there(self) -> None:
            """The row at t=0 is the vacated edge and is filled; t=2 reads a coordinate absent for its own reason and drops (#987)."""
            from tests.differential import differential

            sources = {'t': [0, 1, 2], 'usable': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 0.0, 1.0]})}
            with differential(ZERO_EDGE, sources, lp=True) as run:
                assert run.relational.metrics().rows == 2, 't=0 and t=1 are built, and t=2 drops'
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'take at t=2, capped by nothing'

        def test_a_per_entity_offset_fills_its_own_edge_and_not_the_condition_under_it(self) -> None:
            """Which coordinates are vacated is per entity; take at the last month is capped by nothing (#1049)."""
            from tests.differential import differential

            sources = {
                'g': ['a'],
                't': [0, 1, 2],
                'steps': pl.DataFrame({'g': ['a'], 'value': [1]}),
                'usable': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 0.0, 1.0]}),
            }
            with differential(BY_PARAMETER, sources, lp=True) as run:
                assert run.relational.metrics().rows == 2, 'the vacated edge and the month after it'
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'take at the last month'

        def test_a_group_less_coordinate_stays_absent_under_a_condition_that_removes_nothing(self) -> None:
            """A condition that removes no row decides no row, with a presence table or without one."""
            from tests.differential import differential

            spec = override(IN_GROUPS, [{'mappings': {'t': {'season': {'missing': 'absent'}}}}])
            sources = {
                't': [0, 1, 2, 3],
                't.season': pl.DataFrame({'t': [0, 1, 2], 'season': ['s1', 's1', 's2']}),
                'season': ['s1', 's2'],
                'usable': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [1.0, 1.0, 1.0, 1.0]}),
            }
            with differential(spec, sources, lp=True) as run:
                assert run.relational.metrics().rows == 3, 'a row at each snapshot in a season'
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'take at the snapshot in none'

        def test_a_grouped_shift_fills_each_groups_edge_and_not_the_condition_under_it(self) -> None:
            """Each season's opening snapshot is vacated and filled; the one reading the absent snapshot drops."""
            from tests.differential import differential

            sources = {
                't': [0, 1, 2, 3],
                't.season': pl.DataFrame({'t': [0, 1, 2, 3], 'season': ['s1', 's1', 's2', 's2']}),
                'season': ['s1', 's2'],
                'usable': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [0.0, 1.0, 1.0, 1.0]}),
            }
            with differential(IN_GROUPS, sources, lp=True) as run:
                assert run.relational.metrics().rows == 3, 'two opening rows filled, and t=1 drops'
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'take at t=1, capped by nothing'

        def test_a_coordinate_the_mapping_sends_nowhere_is_absent_rather_than_vacated(self) -> None:
            """A snapshot in no season never had a predecessor to lose, so edge=0 does not speak for it (#1061)."""
            from tests.differential import differential

            spec = override(
                IN_GROUPS,
                [
                    {
                        'mappings': {'t': {'season': {'missing': 'absent'}}},
                        'parameters': {'usable': None},
                        'variables': {'level': {'where': None}},
                    }
                ],
            )
            sources = {
                't': [0, 1, 2, 3],
                't.season': pl.DataFrame({'t': [0, 1, 2], 'season': ['s1', 's1', 's2']}),
                'season': ['s1', 's2'],
            }
            with differential(spec, sources, lp=True) as run:
                assert run.relational.metrics().rows == 3, 'a row at each snapshot in a season'
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'take at the snapshot in none'

        def test_a_forward_shift_with_a_zero_edge_keeps_the_last_row(self) -> None:
            """edge=0 fills the vacated position, so the last row is built, as `0 <= 7` (#830)."""
            from tests.differential import differential

            spec = override(
                REINDEXED,
                [{'constraints': {'r': {'dims': ['t'], 'expression': 'shift(x, along=t, offset=-1, edge=0) <= dt'}}}],
            )
            with differential(spec, reindexed_sources(), lp=True) as run:
                assert run.relational.metrics().rows == 3, 'every row, the last as 0 <= 7'

        @pytest.mark.parametrize(
            ('where', 'objective', 'x'),
            [
                pytest.param({}, 2.0, [0.0, 1.0, 1.0], id='edge-zero-alone-binds-the-vacated-row'),
                pytest.param(
                    {'constraints': {'c': {'where': 't > 0'}}}, 12.0, [10.0, 1.0, 1.0], id='and-a-where-frees-it'
                ),
            ],
        )
        def test_edge_zero_alone_binds_the_vacated_row(self, where: dict, objective: float, x: list[float]) -> None:
            """edge=0 alone solves, and the answer is wrong in the direction that looks like a tight model; a where frees the row."""
            spec = override(
                REINDEXED,
                [OVER_DATA, {'constraints': {'c': {'expression': 'x <= shift(dt, along=t, offset=1, edge=0)'}}}, where],
            )
            sources = {'t': [0, 1, 2], 'dt': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 1.0, 1.0]})}
            with sps.solve(spec, sources) as result:
                assert result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'the sum of x'
                assert in_coordinate_order(result.primal('x')) == pytest.approx(x, rel=1e-9, abs=1e-9), 'x by t'

        @pytest.mark.parametrize(
            'patch',
            [pytest.param({}, id='bare'), pytest.param({'constraints': {'c': {'where': 't > 0'}}}, id='under-a-where')],
        )
        def test_the_bare_shift_refusal_names_the_pair_that_omits_the_row(self, patch: dict) -> None:
            """edge=0 alone builds, solves and is wrong, so the refusal names where and the trap, and a where does not lift it."""
            with pytest.raises(sps.errors.LanguageError) as refused:
                sps.check(override(REINDEXED, [OVER_DATA, patch]))
            assert str(refused.value) == BARE_SHIFT_REFUSAL, 'the refusal is this sentence, to the letter'

    class TestAnOffsetThatDiffersPerEntityOrPerGroup:
        def test_a_per_entity_offset_writes_a_nonzero_edge_where_that_entity_vacates(self) -> None:
            """Efficiencies 1, 2, 4 give caps 10, 10, 5; the first from the edge's own 1 (#1049)."""
            from tests.differential import differential

            sources = {
                'g': ['a'],
                't': [0, 1, 2],
                'lead': pl.DataFrame({'g': ['a'], 'value': [1]}),
                'eff': pl.DataFrame({'g': ['a', 'a', 'a'], 't': [0, 1, 2], 'value': [1.0, 2.0, 4.0]}),
            }
            with differential(BY_PARAMETER_CONSTANT, sources, lp=True) as run:
                assert run.relational.metrics().rows == 3, 'a row at each month, the first reading the edge'
                assert run.result.objective == pytest.approx(25.0, rel=1e-9, abs=1e-9), 'caps of 10, 10 and 5'

        def test_an_offset_may_differ_per_entity_and_per_group_at_once(self) -> None:
            """The lead is read at the pair; 'b' alone vacates both rows of the season it leads by two."""
            from tests.differential import differential

            sources = {
                'g': ['a', 'b'],
                't': [0, 1, 2, 3],
                't.season': pl.DataFrame({'t': [0, 1, 2, 3], 'season': ['s1', 's1', 's2', 's2']}),
                'season': ['s1', 's2'],
                'lead': pl.DataFrame(
                    {'g': ['a', 'a', 'b', 'b'], 'season': ['s1', 's2', 's1', 's2'], 'value': [1, 1, 1, 2]}
                ),
                'v': pl.DataFrame(
                    {
                        'g': ['a'] * 4 + ['b'] * 4,
                        't': [0, 1, 2, 3] * 2,
                        'value': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                    }
                ),
            }
            with differential(PER_ENTITY_AND_PER_GROUP, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(9.0, rel=1e-9, abs=1e-9), 'the sum of x'
                assert in_coordinate_order(run.result.primal('x')) == pytest.approx(
                    [0.0, 1.0, 0.0, 3.0, 0.0, 5.0, 0.0, 0.0], rel=1e-9, abs=1e-9
                ), 'x by g and t'

        @pytest.mark.parametrize(
            ('patch', 'rows', 'objective'),
            [
                pytest.param({}, 3, 30.0, id='fill-bare-operand'),
                pytest.param({'variables': {'level': {'where': 't > 0'}}}, 2, 40.0, id='fill-narrowed-operand'),
                pytest.param(
                    {
                        'constraints': {
                            'link': {'expression': "take <= shift(level, along=t, offset=steps, edge='wrap')"}
                        }
                    },
                    3,
                    30.0,
                    id='wrap-bare-operand',
                ),
                pytest.param(
                    {
                        'constraints': {
                            'link': {'expression': "take <= shift(level, along=t, offset=steps, edge='wrap')"}
                        },
                        'variables': {'level': {'where': 't > 0'}},
                    },
                    2,
                    40.0,
                    id='wrap-narrowed-operand',
                ),
            ],
        )
        def test_an_absent_offset_leaves_the_shift_absent(self, patch: dict, rows: int, objective: float) -> None:
            """Where a per-entity offset has no row the shift is absent and so is the row, so each take[b, t] is free (#2093)."""
            from tests.differential import differential

            sources = {'g': ['a', 'b'], 't': [0, 1, 2], 'steps': pl.DataFrame({'g': ['a'], 'value': [1]})}
            with differential(override(ABSENT_OFFSET, [patch]), sources) as run:
                assert run.relational.metrics().rows == rows, 'a row at each t of a whose shift has a value'
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'the sum of take'

        def test_a_named_offset_must_say_what_the_vacated_positions_contribute(self) -> None:
            """A per-entity offset vacates a different coordinate per entity, which a presence table keyed by the dimension cannot carry."""
            with pytest.raises(sps.errors.LanguageError, match='vacated positions absent'):
                sps.check(named_spec('shift_per_entity', NAMED_OFFSET_WITH_NO_EDGE))

        def test_a_per_group_offset_translates_each_group_by_its_own_lag(self) -> None:
            """Two periods lead by one and by two, which no single offset reproduces (#1161)."""
            from tests.differential import differential

            sources = {
                't': [0, 1, 2, 3, 4, 5],
                't.period': pl.DataFrame({'t': [0, 1, 2, 3, 4, 5], 'period': [2030, 2030, 2030, 2050, 2050, 2050]}),
                'period': [2030, 2050],
                'lead': pl.DataFrame({'period': [2030, 2050], 'value': [1, 2]}),
                'cap': pl.DataFrame({'t': [0, 1, 2, 3, 4, 5], 'value': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]}),
            }
            with differential(PER_GROUP_OFFSET, sources, lp=True) as run:
                assert run.relational.metrics().rows == 6, 'a row at every snapshot'
                assert run.result.objective == pytest.approx(70.0, rel=1e-9, abs=1e-9), 'the sum of take'
                assert in_coordinate_order(run.result.primal('take')) == pytest.approx(
                    [0.0, 10.0, 20.0, 0.0, 0.0, 40.0], rel=1e-9, abs=1e-9
                ), 'take by t'
                reads = run.model.constraints['link']
                assert list(reads.coords) == ['t'], f'the linopy lane builds link over {list(reads.coords)}'
                assert int((reads.labels != -1).sum()) == 6, 'and builds a row of it at every snapshot'

        @pytest.mark.parametrize('edge', [pytest.param("'wrap'", id='wrap'), pytest.param('0', id='fill')])
        def test_an_offset_may_differ_per_entity(self, edge: str) -> None:
            """Each unit orders one of its own lead times before the demand, not a shared one."""
            from tests.differential import differential

            arrive = {'dims': ['g', 't'], 'expression': f'shift(x, along=t, offset=lead, edge={edge}) >= demand'}
            sources = {
                'g': ['slow', 'fast'],
                't': [0, 1, 2, 3],
                'lead': pl.DataFrame({'g': ['slow', 'fast'], 'value': [1, 2]}),
                'demand': pl.DataFrame(
                    {
                        'g': ['slow'] * 4 + ['fast'] * 4,
                        't': [0, 1, 2, 3] * 2,
                        'value': [0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0],
                    }
                ),
            }
            with differential(override(PER_ENTITY_OFFSET, [{'constraints': {'arrive': arrive}}]), sources) as run:
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'five ordered by each unit'
                assert by_coordinate(run.result.primal('x')) == pytest.approx(
                    {
                        ('fast', '1'): 5.0,
                        ('slow', '2'): 5.0,
                        ('fast', '0'): 0.0,
                        ('fast', '2'): 0.0,
                        ('fast', '3'): 0.0,
                        ('slow', '0'): 0.0,
                        ('slow', '1'): 0.0,
                        ('slow', '3'): 0.0,
                    },
                    rel=1e-9,
                    abs=1e-9,
                ), 'fast orders two steps before the demand and slow one'

    class TestAShiftOverAParameter:
        @pytest.mark.parametrize(
            ('edge', 'x'),
            [
                pytest.param(
                    "'wrap'", [7.0, 5.0, 6.0], id='a-wrapping-shift-re-indexes-a-parameter-so-t0-reads-the-last-value'
                ),
                pytest.param(
                    '0', [0.0, 5.0, 6.0], id='a-filled-shift-re-indexes-a-parameter-and-the-vacated-position-pins'
                ),
            ],
        )
        def test_a_shift_re_indexes_a_parameter(self, edge: str, x: list[float]) -> None:
            """The operand is any node, so these operators read a parameter and not only a variable."""
            from tests.differential import differential

            row = {'dims': ['t'], 'expression': f'x <= shift(dt, along=t, offset=1, edge={edge})'}
            with differential(override(REINDEXED, [{'constraints': {'r': row}}]), reindexed_sources(), lp=True) as run:
                assert in_coordinate_order(run.result.primal('x')) == pytest.approx(x, rel=1e-9, abs=1e-9), 'x by t'

        def test_a_bare_shift_over_data_is_refused_rather_than_filled(self) -> None:
            """A parameter has no absence to propagate, so the coordinate with no value is refused at load (#289)."""
            bare = {'constraints': {'r': {'dims': ['t'], 'expression': 'x <= shift(dt, along=t, offset=1)'}}}
            with pytest.raises(sps.errors.LanguageError) as refused:
                sps.check(override(REINDEXED, [bare]))
            for words in ('edge=0', "edge='wrap'"):
                assert words in str(refused.value), f'the refusal names {words}: {refused.value}'

        def test_the_fill_a_product_wants_is_one_not_zero(self) -> None:
            """The fill is the identity of the position; 0 would force x to zero at the first coordinate."""
            from tests.differential import differential

            row = {'dims': ['t'], 'expression': 'x * shift(dt, along=t, offset=1, edge=1) <= 10'}
            sources = {'t': [0, 1, 2], 'dt': pl.DataFrame({'t': [0, 1, 2], 'value': [2.0, 4.0, 5.0]})}
            with differential(override(REINDEXED, [{'constraints': {'c': row}}]), sources, lp=True) as run:
                assert in_coordinate_order(run.result.primal('x')) == pytest.approx(
                    [10.0, 5.0, 2.5], rel=1e-9, abs=1e-9
                ), 'x by t'

        def test_a_wrap_follows_the_declared_order_and_not_the_sorted_labels(self) -> None:
            """Labels sort t10, t8, t9, and the wrap reads the position before each in the order the labels were given."""
            from tests.differential import differential

            spec = override(
                rename(named_spec('over_g'), {'g': 't'}),
                [
                    {
                        'dimensions': {'t': {'ordered': True}},
                        'parameters': {'dt': {'dims': ['t']}},
                        'constraints': {
                            'r': {'dims': ['t'], 'expression': "x <= shift(dt, along=t, offset=1, edge='wrap')"}
                        },
                        'objective': {'sense': 'maximize'},
                    }
                ],
            )
            sources = {
                't': ['t8', 't9', 't10'],
                'dt': pl.DataFrame({'t': ['t8', 't9', 't10'], 'value': [5.0, 6.0, 7.0]}),
            }
            with differential(spec, sources, lp=True) as run:
                assert by_coordinate(run.result.primal('x')) == pytest.approx(
                    {('t8',): 7.0, ('t9',): 5.0, ('t10',): 6.0}, rel=1e-9, abs=1e-9
                ), 'each x reads dt at the label given before it'

    class TestHowAnEdgeIsWritten:
        @pytest.mark.parametrize(
            'edge',
            [
                pytest.param("'wrap'", id='single'),
                pytest.param('"wrap"', id='double'),
                pytest.param('0', id='zero-fill'),
            ],
        )
        def test_an_edge_policy_is_quoted_or_a_number(self, edge: str) -> None:
            """A bare word in a kwarg value is a name to resolve, so the closed keyword is quoted and a number is bare."""
            row = {'dims': ['t', 'wrap'], 'expression': f'x - shift(x, along=t, offset=1, edge={edge}) <= 1'}
            sps.check(override(A_DIMENSION_CALLED_WRAP, [{'constraints': {'r': row}}]))

        def test_a_bare_wrap_names_a_dimension_and_is_refused(self) -> None:
            """The model declares a dimension called wrap, so one token cannot mean two things."""
            row = {'dims': ['t', 'wrap'], 'expression': 'x - shift(x, along=t, offset=1, edge=wrap) <= 1'}
            with pytest.raises(ValueError, match='has no quotes') as refused:
                sps.check(override(A_DIMENSION_CALLED_WRAP, [{'constraints': {'r': row}}]))
            assert "edge='wrap'" in str(refused.value), f'the refusal names the quoted spelling: {refused.value}'

        def test_a_quoted_keyword_outside_a_kwarg_does_not_parse(self) -> None:
            """Quotes are for closed keywords in kwarg values, not for arithmetic."""
            row = {'dims': ['t', 'wrap'], 'expression': "x - 'wrap' <= 1"}
            with pytest.raises(
                ValueError, match="'wrap' is a quoted keyword, which is allowed only as an operator argument"
            ):
                sps.check(override(A_DIMENSION_CALLED_WRAP, [{'constraints': {'r': row}}]))


class TestEdgeCases:
    class TestWhatAShiftReadsWhereItHasNoPredecessor:
        """What a shift reads where it has no predecessor: nothing, the far end, or a fill."""

        def test_a_forward_shift_drops_the_row_at_the_far_end_on_both_lanes(self):
            """`by=-1` is the mirror of the test above: the *last* snapshot has no successor (#837)."""
            from tests.differential import differential

            forward = _storage_variant('shift(soc, along=snapshot, offset=-1)')
            with differential(forward, _dimmed(storage_inputs())) as run:
                soc, charge, discharge = _soc_trace(run.result)
                assert np.allclose(soc[:-1], soc[1:] + 0.9 * charge[:-1] - discharge[:-1], atol=1e-6), (
                    'the recurrence reads forwards, and holds up to the second-to-last snapshot'
                )
                assert run.model.constraints['soc_balance'].labels.values[-1] == -1, (
                    'the last snapshot has no successor, so no row is built for it'
                )

        def test_a_forward_shift_with_a_zero_edge_keeps_the_far_row_on_both_lanes(self):
            """`edge=0` fills what `by=-1` vacates, so the row at the far end survives (#830)."""
            from tests.differential import differential

            filled = _storage_variant('shift(soc, along=snapshot, offset=-1, edge=0)')
            with differential(filled, _dimmed(storage_inputs())) as run:
                soc, charge, discharge = _soc_trace(run.result)
                assert run.model.constraints['soc_balance'].labels.values[-1] != -1, (
                    'edge=0 asks for a value at the boundary, so the last row is built rather than dropped'
                )
                assert np.allclose(soc[-1], 0.9 * charge[-1] - discharge[-1], atol=1e-6), (
                    'at the last snapshot the vacated successor contributes zero, not a wraparound'
                )

        @pytest.mark.parametrize(
            ('expression', 'x'),
            [
                pytest.param('x >= shift(dt + 2 * dt, along=t, offset=1, edge=4)', [4.0, 3.0, 6.0], id='alone'),
                pytest.param(
                    'x >= 36 / shift(dt + 2 * dt, along=t, offset=1, edge=4)', [9.0, 12.0, 6.0], id='as-a-divisor'
                ),
            ],
        )
        def test_a_nonzero_edge_over_a_sum_is_written_once(self, expression: str, x: list[float]) -> None:
            """Each term of the sum wrote the edge, so the vacated step read it once per term (#NNNN)."""
            from tests.differential import differential

            spec = override(
                REINDEXED,
                [
                    {
                        'variables': {'x': {'bounds': {'upper': 100}}},
                        'constraints': {'c': {'dims': ['t'], 'expression': expression}},
                        'objective': {'sense': 'minimize'},
                    }
                ],
            )
            sources = {'t': [0, 1, 2], 'dt': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 2.0, 3.0]})}
            with differential(spec, sources, lp=True) as run:
                assert in_coordinate_order(run.result.primal('x')) == pytest.approx(x, rel=1e-9, abs=1e-9), 'x by t'

        def test_an_operand_absent_at_every_coordinate_has_no_edge_to_fill(self) -> None:
            """With no coordinate the operand lacks its one line whole, as a wider operand lacks a line of its own, so no row reads the edge (#2310)."""
            from tests.differential import differential

            sources = {'t': [0, 1, 2], 'usable': pl.DataFrame({'t': [0, 1, 2], 'value': [0.0, 0.0, 0.0]})}
            with differential(ZERO_EDGE, sources, lp=True) as run:
                assert run.relational.metrics().rows == 0, 'no row, the edge included'
                assert run.result.objective == pytest.approx(30.0, rel=1e-9, abs=1e-9), (
                    'take at every t, capped by nothing'
                )

        def test_a_forward_shift_vacates_the_last_row(self) -> None:
            """offset=-1 reads the next position, so the last has none and its row is not built (#837)."""
            from tests.differential import differential

            spec = override(
                REINDEXED, [{'constraints': {'r': {'dims': ['t'], 'expression': 'shift(x, along=t, offset=-1) <= dt'}}}]
            )
            with differential(spec, reindexed_sources(), lp=True) as run:
                assert run.relational.metrics().rows == 2, 'no row at the last t'
                assert in_coordinate_order(run.result.primal('x')) == pytest.approx(
                    [10.0, 5.0, 6.0], rel=1e-9, abs=1e-9
                ), 'x at t=0 is capped by its bound alone'

    class TestAnOffsetThatDiffersPerEntityOrPerGroup:
        @pytest.mark.parametrize(
            ('edge', 'objective'), [pytest.param("'wrap'", 7.0, id='wrap'), pytest.param('0', 3.0, id='fill')]
        )
        def test_an_offset_with_no_dimensions_is_one_offset_for_every_position(
            self, edge: str, objective: float
        ) -> None:
            """A dimensionless int offset moves every position as the literal offset=1 does (#1891)."""
            from tests.differential import differential

            row = {'dims': ['t'], 'expression': f'x >= shift(p, along=t, offset=k, edge={edge})'}
            sources = {'t': [1, 2, 3], 'k': 1, 'p': [1.0, 2.0, 4.0]}
            spec = named_spec(
                'over_t',
                {'parameters': {'k': {'dims': [], 'dtype': 'int'}, 'p': {'dims': ['t']}}, 'constraints': {'c': row}},
            )
            with differential(spec, sources) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the sum of p one step back'
                )

        def test_a_per_group_offset_over_a_variable_vacates_each_groups_opening_rows(self) -> None:
            """The period leading by two has both opening rows capped by the edge; the snapshot in no period by nothing (#1061)."""
            from tests.differential import differential

            sources = {
                't': [0, 1, 2, 3, 4, 5, 6],
                't.period': pl.DataFrame({'t': [0, 1, 2, 3, 4, 5], 'period': [1, 1, 1, 2, 2, 2]}),
                'period': [1, 2],
                'lead': pl.DataFrame({'period': [1, 2], 'value': [1, 2]}),
                'cap': pl.DataFrame({'t': [0, 1, 2, 3, 4, 5, 6], 'value': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]}),
            }
            with differential(PER_GROUP_OFFSET_VARIABLE, sources, lp=True) as run:
                assert run.relational.metrics().rows == 6, 'a row at each snapshot in a period'
                assert run.result.objective == pytest.approx(170.0, rel=1e-9, abs=1e-9), 'the sum of take'
                assert in_coordinate_order(run.result.primal('take')) == pytest.approx(
                    [0.0, 10.0, 20.0, 0.0, 0.0, 40.0, 100.0], rel=1e-9, abs=1e-9
                ), 'take by t'

    class TestAShiftOverAShift:
        @pytest.mark.parametrize(
            ('shifted', 'objective'),
            [
                pytest.param('shift(shift(x, along=t, offset=1), along=t, offset=1)', 59.25, id='same-dim'),
                pytest.param('shift(shift(x, along=t, offset=1), along=g, offset=1)', 63.0, id='cross-dim'),
                pytest.param('shift(shift(x, along=g, offset=1), along=t, offset=1)', 63.0, id='cross-dim-reversed'),
                pytest.param(
                    'shift(shift(shift(x, along=t, offset=1), along=g, offset=1), along=t, offset=1)',
                    66.0,
                    id='triple-mixed',
                ),
                pytest.param('shift(shift(x, along=t, offset=1, edge=0), along=t, offset=1)', 41.25, id='inner-fill'),
                pytest.param(
                    "shift(shift(x, along=t, offset=1), along=t, offset=1, edge='wrap')", 47.4375, id='outer-wrap'
                ),
            ],
        )
        def test_a_nested_shift_agrees_with_the_oracle(self, shifted: str, objective: float) -> None:
            """A shift over a shift, in every arrangement of edge and dimension; the coefficient and the + 1 make the row bind."""
            from tests.differential import differential

            row = {'dims': ['g', 't'], 'expression': f'x <= 0.5 * {shifted} + 1'}
            sources = {'t': [0, 1, 2, 3, 4], 'g': ['a', 'b'], 'c': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 2.0]})}
            with differential(override(NESTED, [{'constraints': {'k': row}}]), sources) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'the weighted sum of x'
