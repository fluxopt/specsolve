"""shift over ``examples/storage.yaml``, whose battery recurrence both lanes have to couple alike, and over small models.

The small models hold an edge, a per-entity or per-group offset, a shift over a parameter or a shift, and each refusal.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from tests.helpers import EXAMPLES_DIR, by_coordinate, in_coordinate_order, override, spec_mapping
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
    **{
        'parameters.ramp_max': {'dims': ['generator']},
        'constraints.ramp_up': {
            'dims': ['snapshot', 'generator'],
            'where': 'snapshot > 0',
            'expression': 'p - shift(p, along=snapshot, offset=1) <= ramp_max',
        },
    },
)


#: ``take`` under ``level``, which is absent where ``usable`` says so; a test adds the row between them.
NARROWED_OPERAND = Path(__file__).parent / 'specs' / 'narrowed_operand.yaml'

#: The row the cases over :data:`NARROWED_OPERAND` add: ``take`` capped by ``level`` one step back, the edge filled.
ZERO_EDGE_LINK = {'constraints.link': {'dims': ['t'], 'expression': 'take <= shift(level, along=t, offset=1, edge=0)'}}

#: ``take`` capped by ``level`` a per-entity lead back, ``level`` absent where ``usable`` is not positive.
BY_PARAMETER = spec_mapping("""
dimensions:
  g: {dtype: str}
  t: {dtype: int, ordered: true}
parameters:
  lead: {dims: [g], dtype: int}
  usable: {dims: [t]}
variables:
  level: {dims: [g, t], where: usable > 0, bounds: {lower: 0, upper: 10}}
  take: {dims: [g, t], bounds: {lower: 0, upper: 10}}
constraints:
  link: {dims: [g, t], expression: 'take <= shift(level, along=t, offset=lead, edge=0)'}
objective: {sense: maximize, expression: 'sum(sum(take, over=g), over=t) - 1000 * sum(sum(level, over=g), over=t)'}
""")

#: ``take`` capped by ``level`` one step back within its season, ``level`` absent where ``usable`` is not positive.
IN_GROUPS = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
  season: {dtype: str}
relations:
  season_of: {key: t, values: season}
parameters:
  usable: {dims: [t]}
variables:
  level: {dims: [t], where: usable > 0, bounds: {lower: 0, upper: 10}}
  take: {dims: [t], bounds: {lower: 0, upper: 10}}
constraints:
  link: {dims: [t], expression: 'take <= shift(level, along=t, offset=1, edge=0, within=season_of[season])'}
objective: {sense: maximize, expression: 'sum(take, over=t) - 1000 * sum(level, over=t)'}
""")

#: ``x`` capped by an efficiency a per-entity lead back, the edge filled with one.
BY_PARAMETER_CONSTANT = spec_mapping("""
dimensions:
  g: {dtype: str}
  t: {dtype: int, ordered: true}
parameters:
  lead: {dims: [g], dtype: int}
  eff: {dims: [g, t]}
variables:
  x: {dims: [g, t], bounds: {lower: 0, upper: 10}}
constraints:
  link: {dims: [g, t], expression: 'x * shift(eff, along=t, offset=lead, edge=1) <= 10'}
objective: {sense: maximize, expression: 'sum(sum(x, over=g), over=t)'}
""")

#: ``p`` reads ``v`` a lead back that is given per entity and per season.
PER_ENTITY_AND_PER_GROUP = spec_mapping("""
dimensions:
  g: {dtype: str}
  t: {dtype: int, ordered: true}
  season: {dtype: str}
relations:
  season_of: {key: t, values: season}
parameters:
  lead: {dims: [g, season], dtype: int}
  v: {dims: [g, t]}
variables:
  p: {dims: [g, t], bounds: {lower: -100, upper: 100}}
constraints:
  reads: {dims: [g, t], expression: 'p == shift(v, along=t, offset=lead, within=season_of[season], edge=0)'}
objective: {sense: minimize, expression: sum(p)}
""")

#: ``y`` capped by ``x`` an offset back that has no row for ``b``.
ABSENT_OFFSET = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
  u: {dtype: str}
parameters:
  'off': {dims: [u], dtype: int, missing: absent}
variables:
  x: {dims: [t, u], bounds: {lower: 0, upper: 10}}
  y: {dims: [t, u], bounds: {lower: 0, upper: 10}}
constraints:
  c: {dims: [t, u], expression: 'y <= shift(x, along=t, offset=off, edge=0)'}
objective: {sense: maximize, expression: sum(y) - sum(x)}
""")

#: A per-entity offset that says nothing of the positions it vacates.
NAMED_OFFSET_WITH_NO_EDGE = spec_mapping("""
dimensions:
  g: {dtype: str}
  t: {dtype: int, ordered: true}
parameters:
  lead: {dims: [g], dtype: int}
variables:
  x: {dims: [g, t], bounds: {lower: 0, upper: 1}}
constraints:
  k: {dims: [g, t], expression: 'x >= shift(x, along=t, offset=lead)'}
objective: {sense: minimize, expression: sum(x * 1.0)}
""")

#: An offset with no dimensions, and ``x`` to cover ``p`` under a row a test writes.
ONE_OFFSET = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
parameters:
  k: {dims: [], dtype: int}
  p: {dims: [t]}
variables:
  x: {dims: [t], bounds: {lower: 0}}
objective: {sense: minimize, expression: sum(x)}
""")

#: ``x`` under a row over the parameter ``dt`` that a test writes.
REINDEXED = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
parameters:
  dt: {dims: [t]}
variables:
  x: {dims: [t], bounds: {lower: 0, upper: 100}}
objective: {sense: maximize, expression: 'sum(x, over=t)'}
""")

#: A model that declares a dimension called ``wrap``, under a row a test writes.
A_DIMENSION_CALLED_WRAP = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
  wrap: {dtype: str}
parameters:
  c: {dims: [t]}
variables:
  x: {dims: [t, wrap], bounds: {lower: 0, upper: 5}}
objective: {sense: maximize, expression: sum(x * c)}
""")

#: ``x`` capped by a bare shift of the parameter ``dt``.
OVER_DATA = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
parameters:
  dt: {dims: [t]}
variables:
  x: {dims: [t], bounds: {lower: 0, upper: 5}}
constraints:
  c: {dims: [t], expression: 'x <= shift(dt, along=t, offset=1)'}
objective: {sense: maximize, expression: sum(x)}
""")

#: The refusal of a bare shift over data, whole.
BARE_SHIFT_REFUSAL = (
    "Constraint 'c': shift() over an expression with no variable leaves the vacated positions with no value. "
    'Write which you mean:\n'
    "  shift(x, along=d, offset=n, edge='wrap')   the dimension really is cyclic\n"
    '  shift(x, along=d, offset=n, edge=0)        the vacated positions contribute zero\n'
    '  ...and a where: excluding them        the vacated rows should not exist at all\n'
    'A where: alone does not remove this refusal, and edge=0 alone keeps a row whose bound is that zero.'
)

#: ``p`` over two dimensions under a row of nested shifts a test writes.
NESTED = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
  g: {dtype: str, ordered: true}
parameters:
  c: {dims: [g]}
variables:
  p: {dims: [t, g], bounds: {lower: 0, upper: 5}}
objective: {sense: maximize, expression: sum(p * c)}
""")

#: ``take`` capped by ``level``, pinned at ``cap``, a lead back per season; one snapshot is in no season.
PER_GROUP_OFFSET_VARIABLE = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
  season: {dtype: str}
relations:
  season_of: {key: t, values: season, missing: absent}
parameters:
  lead: {dims: [season], dtype: int}
  cap: {dims: [t]}
variables:
  level: {dims: [t], bounds: {lower: cap, upper: cap}}
  take: {dims: [t], bounds: {lower: 0, upper: 100}}
constraints:
  link: {dims: [t], expression: 'take <= shift(level, along=t, offset=lead, within=season_of[season], edge=0)'}
objective: {sense: maximize, expression: 'sum(take, over=t)'}
""")

#: ``p`` reads ``v`` a lead back given per period.
PER_GROUP_OFFSET = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
  period: {dtype: int, ordered: true}
relations:
  period_of: {key: t, values: period}
parameters:
  lead: {dims: [period], dtype: int}
  v: {dims: [t]}
variables:
  p: {dims: [t], bounds: {lower: -100, upper: 100}}
constraints:
  reads: {dims: [t], expression: 'p == shift(v, along=t, offset=lead, within=period_of[period], edge=0)'}
objective: {sense: minimize, expression: sum(p)}
""")

#: Orders that arrive a per-unit lead time later, under a row a test writes.
PER_ENTITY_OFFSET = spec_mapping("""
dimensions:
  g: {dtype: str}
  t: {dtype: int, ordered: true}
parameters:
  lead: {dims: [g], dtype: int}
  c: {dims: [g]}
  demand: {dims: [g, t]}
variables:
  order: {dims: [g, t], bounds: {lower: 0, upper: 9}}
objective: {sense: minimize, expression: sum(order * c)}
""")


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
            with differential(override(spec_mapping(NARROWED_OPERAND), **ZERO_EDGE_LINK), sources, lp=True) as run:
                assert run.relational.metrics().rows == 2, 't=0 and t=1 are built, and t=2 drops'
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'take at t=2, capped by nothing'

        def test_a_per_entity_offset_fills_its_own_edge_and_not_the_condition_under_it(self) -> None:
            """Which coordinates are vacated is per entity; take at the last month is capped by nothing (#1049)."""
            from tests.differential import differential

            sources = {
                'g': ['a'],
                't': [0, 1, 2],
                'lead': pl.DataFrame({'g': ['a'], 'value': [1]}),
                'usable': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 0.0, 1.0]}),
            }
            with differential(BY_PARAMETER, sources, lp=True) as run:
                assert run.relational.metrics().rows == 2, 'the vacated edge and the month after it'
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'take at the last month'

        def test_a_group_less_coordinate_stays_absent_under_a_condition_that_removes_nothing(self) -> None:
            """A condition that removes no row decides no row, with a presence table or without one."""
            from tests.differential import differential

            spec = override(IN_GROUPS, **{'relations.season_of.missing': 'absent'})
            sources = {
                't': [0, 1, 2, 3],
                'season_of': pl.DataFrame({'t': [0, 1, 2], 'season': ['s1', 's1', 's2']}),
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
                'season_of': pl.DataFrame({'t': [0, 1, 2, 3], 'season': ['s1', 's1', 's2', 's2']}),
                'season': ['s1', 's2'],
                'usable': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [0.0, 1.0, 1.0, 1.0]}),
            }
            with differential(IN_GROUPS, sources, lp=True) as run:
                assert run.relational.metrics().rows == 3, 'two opening rows filled, and t=1 drops'
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'take at t=1, capped by nothing'

        def test_a_coordinate_the_relation_sends_nowhere_is_absent_rather_than_vacated(self) -> None:
            """A snapshot in no season never had a predecessor to lose, so edge=0 does not speak for it (#1061)."""
            from tests.differential import differential

            spec = override(
                IN_GROUPS,
                **{
                    'relations.season_of.missing': 'absent',
                    'parameters': {},
                    'variables.level': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 10}},
                },
            )
            sources = {
                't': [0, 1, 2, 3],
                'season_of': pl.DataFrame({'t': [0, 1, 2], 'season': ['s1', 's1', 's2']}),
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
                **{'constraints.r': {'dims': ['t'], 'expression': 'shift(x, along=t, offset=-1, edge=0) <= dt'}},
            )
            with differential(spec, reindexed_sources(), lp=True) as run:
                assert run.relational.metrics().rows == 3, 'every row, the last as 0 <= 7'

        @pytest.mark.parametrize(
            ('where', 'objective', 'x'),
            [
                pytest.param({}, 2.0, [0.0, 1.0, 1.0], id='edge-zero-alone-binds-the-vacated-row'),
                pytest.param({'constraints.c.where': 't > 0'}, 7.0, [5.0, 1.0, 1.0], id='and-a-where-frees-it'),
            ],
        )
        def test_edge_zero_alone_binds_the_vacated_row(self, where: dict, objective: float, x: list[float]) -> None:
            """edge=0 alone solves, and the answer is wrong in the direction that looks like a tight model; a where frees the row."""
            spec = override(
                OVER_DATA, **{'constraints.c.expression': 'x <= shift(dt, along=t, offset=1, edge=0)'}, **where
            )
            sources = {'t': [0, 1, 2], 'dt': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 1.0, 1.0]})}
            with sps.solve(spec, sources) as result:
                assert result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'the sum of x'
                assert in_coordinate_order(result.primal('x')) == pytest.approx(x, rel=1e-9, abs=1e-9), 'x by t'

        @pytest.mark.parametrize(
            'patch', [pytest.param({}, id='bare'), pytest.param({'constraints.c.where': 't > 0'}, id='under-a-where')]
        )
        def test_the_bare_shift_refusal_names_the_pair_that_omits_the_row(self, patch: dict) -> None:
            """edge=0 alone builds, solves and is wrong, so the refusal names where and the trap, and a where does not lift it."""
            with pytest.raises(sps.errors.LanguageError) as refused:
                sps.check(override(OVER_DATA, **patch))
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
                'season_of': pl.DataFrame({'t': [0, 1, 2, 3], 'season': ['s1', 's1', 's2', 's2']}),
                'season': ['s1', 's2'],
                'lead': pl.DataFrame(
                    {'g': ['a', 'a', 'b', 'b'], 'season': ['s1', 's2', 's1', 's2'], 'value': [1, 1, 1, 2]}
                ),
                'v': pl.DataFrame(
                    {
                        'g': ['a'] * 4 + ['b'] * 4,
                        't': [0, 1, 2, 3] * 2,
                        'value': [10.0, 20.0, 30.0, 40.0, 1.0, 2.0, 3.0, 4.0],
                    }
                ),
            }
            with differential(PER_ENTITY_AND_PER_GROUP, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(41.0, rel=1e-9, abs=1e-9), 'the sum of p'
                assert in_coordinate_order(run.result.primal('p')) == pytest.approx(
                    [0.0, 10.0, 0.0, 30.0, 0.0, 1.0, 0.0, 0.0], rel=1e-9, abs=1e-9
                ), 'p by g and t'

        @pytest.mark.parametrize(
            ('patch', 'rows', 'objective'),
            [
                pytest.param({}, 3, 30.0, id='fill-bare-operand'),
                pytest.param({'variables.x.where': 't > 0'}, 2, 40.0, id='fill-narrowed-operand'),
                pytest.param(
                    {'constraints.c.expression': "y <= shift(x, along=t, offset=off, edge='wrap')"},
                    3,
                    30.0,
                    id='wrap-bare-operand',
                ),
                pytest.param(
                    {
                        'constraints.c.expression': "y <= shift(x, along=t, offset=off, edge='wrap')",
                        'variables.x.where': 't > 0',
                    },
                    2,
                    40.0,
                    id='wrap-narrowed-operand',
                ),
            ],
        )
        def test_an_absent_offset_leaves_the_shift_absent(self, patch: dict, rows: int, objective: float) -> None:
            """Where a per-entity offset has no row the shift is absent and so is the row, so each y[t, b] is free (#2093)."""
            from tests.differential import differential

            sources = {'t': [0, 1, 2], 'u': ['a', 'b'], 'off': pl.DataFrame({'u': ['a'], 'value': [1]})}
            with differential(override(ABSENT_OFFSET, **patch), sources) as run:
                assert run.relational.metrics().rows == rows, 'a row at each t of a whose shift has a value'
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'the sum of y less x'

        def test_a_named_offset_must_say_what_the_vacated_positions_contribute(self) -> None:
            """A per-entity offset vacates a different coordinate per entity, which a presence table keyed by the dimension cannot carry."""
            with pytest.raises(sps.errors.LanguageError, match='vacated positions absent'):
                sps.check(NAMED_OFFSET_WITH_NO_EDGE)

        def test_a_per_group_offset_translates_each_group_by_its_own_lag(self) -> None:
            """Two periods lead by one and by two, which no single offset reproduces (#1161)."""
            from tests.differential import differential

            sources = {
                't': [0, 1, 2, 3, 4, 5],
                'period_of': pl.DataFrame({'t': [0, 1, 2, 3, 4, 5], 'period': [2030, 2030, 2030, 2050, 2050, 2050]}),
                'period': [2030, 2050],
                'lead': pl.DataFrame({'period': [2030, 2050], 'value': [1, 2]}),
                'v': pl.DataFrame({'t': [0, 1, 2, 3, 4, 5], 'value': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]}),
            }
            with differential(PER_GROUP_OFFSET, sources, lp=True) as run:
                assert run.relational.metrics().rows == 6, 'a row at every snapshot'
                assert run.result.objective == pytest.approx(70.0, rel=1e-9, abs=1e-9), 'the sum of p'
                assert in_coordinate_order(run.result.primal('p')) == pytest.approx(
                    [0.0, 10.0, 20.0, 0.0, 0.0, 40.0], rel=1e-9, abs=1e-9
                ), 'p by t'
                reads = run.model.constraints['reads']
                assert list(reads.coords) == ['t'], f'the linopy lane builds reads over {list(reads.coords)}'
                assert int((reads.labels != -1).sum()) == 6, 'and builds a row of it at every snapshot'

        @pytest.mark.parametrize('edge', [pytest.param("'wrap'", id='wrap'), pytest.param('0', id='fill')])
        def test_an_offset_may_differ_per_entity(self, edge: str) -> None:
            """Each unit orders one of its own lead times before the demand, not a shared one."""
            from tests.differential import differential

            arrive = {'dims': ['g', 't'], 'expression': f'shift(order, along=t, offset=lead, edge={edge}) >= demand'}
            sources = {
                'g': ['slow', 'fast'],
                't': [0, 1, 2, 3],
                'lead': pl.DataFrame({'g': ['slow', 'fast'], 'value': [1, 2]}),
                'c': pl.DataFrame({'g': ['slow', 'fast'], 'value': [1.0, 1.0]}),
                'demand': pl.DataFrame(
                    {
                        'g': ['slow'] * 4 + ['fast'] * 4,
                        't': [0, 1, 2, 3] * 2,
                        'value': [0.0, 0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 5.0],
                    }
                ),
            }
            with differential(override(PER_ENTITY_OFFSET, **{'constraints.arrive': arrive}), sources) as run:
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'five ordered by each unit'
                assert by_coordinate(run.result.primal('order')) == pytest.approx(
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
            with differential(override(REINDEXED, **{'constraints.r': row}), reindexed_sources(), lp=True) as run:
                assert in_coordinate_order(run.result.primal('x')) == pytest.approx(x, rel=1e-9, abs=1e-9), 'x by t'

        def test_a_bare_shift_over_data_is_refused_rather_than_filled(self) -> None:
            """A parameter has no absence to propagate, so the coordinate with no value is refused at load (#289)."""
            spec = override(
                REINDEXED, **{'constraints.r': {'dims': ['t'], 'expression': 'x <= shift(dt, along=t, offset=1)'}}
            )
            with pytest.raises(sps.errors.LanguageError) as refused:
                sps.check(spec)
            for words in ('edge=0', "edge='wrap'"):
                assert words in str(refused.value), f'the refusal names {words}: {refused.value}'

        def test_the_fill_a_product_wants_is_one_not_zero(self) -> None:
            """The fill is the identity of the position; 0 would force x to zero at the first coordinate."""
            from tests.differential import differential

            row = {'dims': ['t'], 'expression': 'x * shift(dt, along=t, offset=1, edge=1) <= 10'}
            sources = {'t': [0, 1, 2], 'dt': pl.DataFrame({'t': [0, 1, 2], 'value': [2.0, 4.0, 5.0]})}
            with differential(override(REINDEXED, **{'constraints.c': row}), sources, lp=True) as run:
                assert in_coordinate_order(run.result.primal('x')) == pytest.approx(
                    [10.0, 5.0, 2.5], rel=1e-9, abs=1e-9
                ), 'x by t'

        def test_a_wrap_follows_the_declared_order_and_not_the_sorted_labels(self) -> None:
            """Labels sort t10, t8, t9, and the wrap reads the position before each in the order the labels were given."""
            from tests.differential import differential

            spec = override(
                REINDEXED,
                **{
                    'dimensions.t': {'dtype': 'str', 'ordered': True},
                    'constraints.r': {'dims': ['t'], 'expression': "x <= shift(dt, along=t, offset=1, edge='wrap')"},
                },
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
            sps.check(override(A_DIMENSION_CALLED_WRAP, **{'constraints.r': row}))

        def test_a_bare_wrap_names_a_dimension_and_is_refused(self) -> None:
            """The model declares a dimension called wrap, so one token cannot mean two things."""
            row = {'dims': ['t', 'wrap'], 'expression': 'x - shift(x, along=t, offset=1, edge=wrap) <= 1'}
            with pytest.raises(ValueError, match='has no quotes') as refused:
                sps.check(override(A_DIMENSION_CALLED_WRAP, **{'constraints.r': row}))
            assert "edge='wrap'" in str(refused.value), f'the refusal names the quoted spelling: {refused.value}'

        def test_a_quoted_keyword_outside_a_kwarg_does_not_parse(self) -> None:
            """Quotes are for closed keywords in kwarg values, not for arithmetic."""
            row = {'dims': ['t', 'wrap'], 'expression': "x - 'wrap' <= 1"}
            with pytest.raises(ValueError, match='Cannot parse the expression'):
                sps.check(override(A_DIMENSION_CALLED_WRAP, **{'constraints.r': row}))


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

        def test_an_operand_absent_at_every_coordinate_has_no_edge_to_fill(self) -> None:
            """With no coordinate the operand lacks its one line whole, as a wider operand lacks a line of its own, so no row reads the edge (#2310)."""
            from tests.differential import differential

            sources = {'t': [0, 1, 2], 'usable': pl.DataFrame({'t': [0, 1, 2], 'value': [0.0, 0.0, 0.0]})}
            with differential(override(spec_mapping(NARROWED_OPERAND), **ZERO_EDGE_LINK), sources, lp=True) as run:
                assert run.relational.metrics().rows == 0, 'no row, the edge included'
                assert run.result.objective == pytest.approx(30.0, rel=1e-9, abs=1e-9), (
                    'take at every t, capped by nothing'
                )

        def test_a_forward_shift_vacates_the_last_row(self) -> None:
            """offset=-1 reads the next position, so the last has none and its row is not built (#837)."""
            from tests.differential import differential

            spec = override(
                REINDEXED, **{'constraints.r': {'dims': ['t'], 'expression': 'shift(x, along=t, offset=-1) <= dt'}}
            )
            with differential(spec, reindexed_sources(), lp=True) as run:
                assert run.relational.metrics().rows == 2, 'no row at the last t'
                assert in_coordinate_order(run.result.primal('x')) == pytest.approx(
                    [100.0, 5.0, 6.0], rel=1e-9, abs=1e-9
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
            with differential(override(ONE_OFFSET, **{'constraints.c': row}), sources) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the sum of p one step back'
                )

        def test_a_per_group_offset_over_a_variable_vacates_each_groups_opening_rows(self) -> None:
            """The season leading by two has both opening rows capped by the edge; the snapshot in no season by nothing (#1061)."""
            from tests.differential import differential

            sources = {
                't': [0, 1, 2, 3, 4, 5, 6],
                'season_of': pl.DataFrame({'t': [0, 1, 2, 3, 4, 5], 'season': ['s1', 's1', 's1', 's2', 's2', 's2']}),
                'season': ['s1', 's2'],
                'lead': pl.DataFrame({'season': ['s1', 's2'], 'value': [1, 2]}),
                'cap': pl.DataFrame({'t': [0, 1, 2, 3, 4, 5, 6], 'value': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]}),
            }
            with differential(PER_GROUP_OFFSET_VARIABLE, sources, lp=True) as run:
                assert run.relational.metrics().rows == 6, 'a row at each snapshot in a season'
                assert run.result.objective == pytest.approx(170.0, rel=1e-9, abs=1e-9), 'the sum of take'
                assert in_coordinate_order(run.result.primal('take')) == pytest.approx(
                    [0.0, 10.0, 20.0, 0.0, 0.0, 40.0, 100.0], rel=1e-9, abs=1e-9
                ), 'take by t'

    class TestAShiftOverAShift:
        @pytest.mark.parametrize(
            ('shifted', 'objective'),
            [
                pytest.param('shift(shift(p, along=t, offset=1), along=t, offset=1)', 59.25, id='same-dim'),
                pytest.param('shift(shift(p, along=t, offset=1), along=g, offset=1)', 63.0, id='cross-dim'),
                pytest.param('shift(shift(p, along=g, offset=1), along=t, offset=1)', 63.0, id='cross-dim-reversed'),
                pytest.param(
                    'shift(shift(shift(p, along=t, offset=1), along=g, offset=1), along=t, offset=1)',
                    66.0,
                    id='triple-mixed',
                ),
                pytest.param('shift(shift(p, along=t, offset=1, edge=0), along=t, offset=1)', 41.25, id='inner-fill'),
                pytest.param(
                    "shift(shift(p, along=t, offset=1), along=t, offset=1, edge='wrap')", 47.4375, id='outer-wrap'
                ),
            ],
        )
        def test_a_nested_shift_agrees_with_the_oracle(self, shifted: str, objective: float) -> None:
            """A shift over a shift, in every arrangement of edge and dimension; the coefficient and the + 1 make the row bind."""
            from tests.differential import differential

            row = {'dims': ['t', 'g'], 'expression': f'p <= 0.5 * {shifted} + 1'}
            sources = {'t': [0, 1, 2, 3, 4], 'g': ['a', 'b'], 'c': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 2.0]})}
            with differential(override(NESTED, **{'constraints.k': row}), sources) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'the weighted sum of p'
