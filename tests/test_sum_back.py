"""sum_back: a trailing window whose width is a literal or data, per entity or per group, and what an absent coordinate is under it."""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import in_coordinate_order, override, spec_mapping

#: Two units told when to start, each staying on for its own number of periods once it does.
UP_TIME = spec_mapping("""
dimensions:
  g: {dtype: str}
  t: {dtype: int, ordered: true}
parameters:
  min_up: {dims: [g], dtype: int}
  must_start: {dims: [g, t]}
  cost: {dims: [g]}
variables:
  started: {dims: [g, t], domain: binary}
  'on': {dims: [g, t], domain: binary}
constraints:
  starts_when_told: {dims: [g, t], expression: started >= must_start}
  stays_up_its_own_time: {dims: [g, t], expression: 'sum_back(started, along=t, window=min_up) <= on'}
objective: {sense: minimize, expression: sum(on * cost)}
""")

#: A minimum up time that stops at each representative day.
DAY_WINDOW = spec_mapping("""
description: A minimum up time that stops at each representative day.
dimensions:
  t: {dtype: int, ordered: true}
  day: {dtype: str}
relations:
  day_of: {key: t, values: day, missing: absent}
parameters:
  must_start: {dims: [t]}
variables:
  started: {dims: [t], domain: binary}
  'on': {dims: [t], domain: binary}
constraints:
  starts_when_told: {dims: [t], expression: started >= must_start}
  stays_up_inside_its_day: {dims: [t], expression: 'sum_back(started, along=t, window=3, within=day_of[day]) <= on'}
objective: {sense: minimize, expression: sum(on)}
""")

#: A window whose width is one number with no dimensions.
SCALAR_WIDTH = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
parameters:
  w: {dims: [], dtype: int}
variables:
  x: {dims: [t], bounds: {lower: 0}}
constraints:
  c: {dims: [t], expression: 'sum_back(x, along=t, window=w) >= 1'}
objective: {sense: minimize, expression: sum(x)}
""")

#: A width per entity that is absent where its data has no row, capping `y` by a window of `x`.
ABSENT_WIDTH = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
  u: {dtype: str}
parameters:
  w: {dims: [u], dtype: int, missing: absent}
  live: {dims: [t], dtype: bool}
variables:
  x: {dims: [t, u], bounds: {lower: 0, upper: 10}}
  y: {dims: [t, u], bounds: {lower: 0, upper: 10}}
constraints:
  c: {dims: [t, u], expression: 'y <= sum_back(x, along=t, window=w)'}
objective: {sense: maximize, expression: sum(y) - 1000 * sum(x)}
""")

#: `level` absent where `usable` says so, and `take` capped only by the row a test patches in.
NARROWED = Path(__file__).parent / 'specs' / 'narrowed_operand.yaml'

#: A window of `x` that is absent where `live` is false, capping `y`.
ONLY_ABSENT = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
parameters:
  live: {dims: [t], dtype: bool}
variables:
  x: {dims: [t], where: live, bounds: {lower: 0, upper: 10}}
  y: {dims: [t], bounds: {lower: 0, upper: 10}}
constraints:
  window: {dims: [t], expression: 'y <= sum_back(x, along=t, window=2)'}
objective: {sense: maximize, expression: 'sum(y, over=t)'}
""")

#: Two to the power of a window whose width is absent where its data has no row.
POWER_OF_A_WINDOW = spec_mapping("""
dimensions:
  s: {dtype: int, ordered: true}
  t: {dtype: str}
parameters:
  a: {dims: [s, t]}
  w: {dims: [t], dtype: int, missing: absent}
variables:
  p: {dims: [s, t], bounds: {lower: 0, upper: 1}}
  q: {dims: [s, t], bounds: {lower: 0, upper: 1}}
constraints:
  c: {dims: [s], expression: 'sum((p + q) * 2 ** sum_back(a, along=s, window=w), over=t) <= 1'}
objective: {sense: maximize, expression: sum(p + q)}
""")

#: A window over an operand that carries a constant beside its variable.
CONSTANT_OPERAND = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
parameters:
  p: {dims: [t]}
variables:
  x: {dims: [t], bounds: {lower: 0, upper: 10}}
constraints:
  w: {dims: [t], expression: 'sum_back(x - p, along=t, window=2) >= 0'}
objective: {sense: minimize, expression: 'sum(x, over=t)'}
""")

#: A window whose width is read through a relation that leaves a coordinate in no season.
WIDTH_THROUGH_A_RELATION = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
  season: {dtype: str}
relations:
  season_of: {key: t, values: season, missing: absent}
parameters:
  w: {dims: [season], dtype: int}
  price: {dims: [t]}
variables:
  x: {dims: [t], bounds: {lower: 0, upper: 5}}
constraints:
  rolling: {dims: [t], expression: 'sum_back(x, along=t, window=w, within=season_of[season]) <= 4'}
objective: {sense: maximize, expression: 'sum(x * price, over=t)'}
""")

#: A window per entity beside a need the entities meet together.
ZERO_WIDTHS = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
  u: {dtype: str}
parameters:
  w: {dims: [u], dtype: int}
  need: {dims: [t]}
variables:
  x: {dims: [t, u], bounds: {lower: 0}}
constraints:
  meet: {dims: [t], expression: 'sum(x, over=u) >= need'}
  window: {dims: [t, u], expression: 'sum_back(x, along=t, window=w) >= 0'}
objective: {sense: minimize, expression: sum(x)}
""")

#: A window per entity over a `level` that is absent where `usable` is zero, capping `take`.
PER_ENTITY_ABSENT = spec_mapping("""
dimensions:
  g: {dtype: str}
  t: {dtype: int, ordered: true}
parameters:
  width: {dims: [g], dtype: int}
  usable: {dims: [t]}
variables:
  level: {dims: [g, t], where: usable > 0, bounds: {lower: 0, upper: 10}}
  take: {dims: [g, t], bounds: {lower: 0, upper: 10}}
constraints:
  capped: {dims: [g, t], expression: 'take <= sum_back(level, along=t, window=width)'}
objective: {sense: maximize, expression: 'sum(sum(take, over=g), over=t) - 1000 * sum(sum(level, over=g), over=t)'}
""")


def _up_time(window: str) -> dict:
    """[`UP_TIME`][] with *window* in place of its own window, read as ``window <= on``."""
    return override(UP_TIME, **{'constraints.stays_up_its_own_time.expression': f'{window} <= on'})


def _up_time_sources(start: int, min_up: tuple[int, int] = (3, 1)) -> dict:
    """Both units of [`UP_TIME`][] told to start at period *start*, the slow one and the fast one up for *min_up*."""
    return {
        'g': ['slow', 'fast'],
        't': [0, 1, 2, 3, 4],
        'min_up': pl.DataFrame({'g': ['slow', 'fast'], 'value': list(min_up)}),
        'cost': pl.DataFrame({'g': ['slow', 'fast'], 'value': [1.0, 1.0]}),
        'must_start': pl.DataFrame(
            {
                'g': ['slow'] * 5 + ['fast'] * 5,
                't': [0, 1, 2, 3, 4] * 2,
                'value': [1.0 if t == start else 0.0 for t in [0, 1, 2, 3, 4] * 2],
            }
        ),
    }


def _day_sources(must_start: list[int]) -> dict:
    """Six hours in two days of three, the unit told to start where *must_start* is one."""
    return {
        't': [0, 1, 2, 3, 4, 5],
        'day': ['early', 'late'],
        'day_of': pl.DataFrame({'t': [0, 1, 2, 3, 4, 5], 'day': ['early'] * 3 + ['late'] * 3}),
        'must_start': pl.DataFrame({'t': [0, 1, 2, 3, 4, 5], 'value': must_start}),
    }


def _within_its_day(window: str) -> dict:
    """[`DAY_WINDOW`][] with *window* in place of its own window, read as ``window <= on``."""
    return override(DAY_WINDOW, **{'constraints.stays_up_inside_its_day.expression': f'{window} <= on'})


def _narrowed(window: str) -> dict:
    """[`NARROWED`][] with `take` capped by *window*."""
    return override(
        spec_mapping(NARROWED), **{'constraints.capped': {'dims': ['t'], 'expression': f'take <= {window}'}}
    )


def _absent_widths() -> dict:
    """[`ABSENT_WIDTH`][]'s data: `w` has a row at `b` alone, and `live` is false at the last period."""
    return {
        't': [0, 1, 2],
        'u': ['a', 'b'],
        'w': pl.DataFrame({'u': ['b'], 'value': [2]}),
        'live': pl.DataFrame({'t': [0, 1, 2], 'value': [True, True, False]}),
    }


def _power_sources() -> dict:
    """[`POWER_OF_A_WINDOW`][]'s data: `w` has a row at `y` alone."""
    return {
        's': [0],
        't': ['x', 'y'],
        'a': pl.DataFrame({'s': [0, 0], 't': ['x', 'y'], 'value': [0.0, 0.0]}),
        'w': pl.DataFrame({'t': ['y'], 'value': [1]}),
    }


class TestContract:
    class TestHowFarAWindowReaches:
        @pytest.mark.parametrize(
            ('window', 'objective', 'on'),
            [
                pytest.param(
                    'sum_back(started, along=t, window=min_up)',
                    2.0,
                    [0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
                    id='acyclic',
                ),
                pytest.param(
                    "sum_back(started, along=t, window=min_up, edge='wrap')",
                    4.0,
                    [0, 0, 0, 0, 1, 1, 1, 0, 0, 1],
                    id='wrap',
                ),
            ],
        )
        def test_a_window_width_may_differ_per_entity(self, window: str, objective: float, on: list[int]) -> None:
            """window= names a parameter, so each unit stays on for its own width; under wrap the slow unit's window reaches around into the first two periods."""
            from tests.differential import differential

            with differential(_up_time(window), _up_time_sources(start=4)) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'one period per start'
                assert in_coordinate_order(run.result.primal('on')) == pytest.approx(on, rel=1e-9, abs=1e-9), (
                    'fast then slow, each over t'
                )

        def test_a_literal_width_is_the_last_n_positions(self) -> None:
            """A literal width reaches back two positions for every unit, and only the last one is on the axis."""
            from tests.differential import differential

            with differential(_up_time('sum_back(started, along=t, window=2)'), _up_time_sources(start=4)) as run:
                assert in_coordinate_order(run.result.primal('on')) == pytest.approx(
                    [0, 0, 0, 0, 1, 0, 0, 0, 0, 1], rel=1e-9, abs=1e-9
                ), 'fast then slow, each over t'

        def test_a_window_at_the_first_position_is_short_not_empty(self) -> None:
            """The lags past the start contribute a zero and not an absence, so a start at the first position lasts its window."""
            from tests.differential import differential

            with differential(UP_TIME, _up_time_sources(start=0)) as run:
                assert in_coordinate_order(run.result.primal('on')) == pytest.approx(
                    [1, 0, 0, 0, 0, 1, 1, 1, 0, 0], rel=1e-9, abs=1e-9
                ), 'fast then slow, each over t'

        def test_a_window_refuses_a_numeric_edge(self) -> None:
            """A window has no vacated coordinate to fill, since a short window is simply short."""
            with pytest.raises(sps.errors.LanguageError, match="takes 'wrap' or nothing"):
                sps.check(_up_time('sum_back(started, along=t, window=min_up, edge=0)'))

        def test_a_window_needs_the_dimension_it_sums_over(self) -> None:
            """Summing back along an axis the operand does not carry says nothing."""
            with pytest.raises(sps.errors.DimensionError, match=re.escape('sum_back(along=t)')):
                sps.check(_up_time('sum_back(sum(started, over=t), along=t, window=min_up)'))

    class TestAWindowPartitionedByAGroup:
        def test_a_partitioned_window_wraps_inside_its_own_group(self) -> None:
            """edge='wrap' closes on the group's size and not the axis's, so the start reaches every hour of its own day and no other."""
            from tests.differential import differential

            spec = _within_its_day("sum_back(started, along=t, window=3, within=day_of[day], edge='wrap')")
            with differential(spec, _day_sources([0, 0, 1, 0, 0, 0])) as run:
                assert run.result.objective == 3.0
                assert in_coordinate_order(run.result.primal('on')) == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0], (
                    'every hour of the early day, exactly'
                )

        def test_an_hour_the_relation_places_in_no_day_reaches_nothing(self) -> None:
            """An hour in no group reaches nothing, not even itself, so its window row has no terms and is not built."""
            from tests.differential import differential

            sources = _day_sources([0, 0, 1, 0, 0, 0]) | {
                'day_of': pl.DataFrame({'t': [0, 1, 2, 3, 4], 'day': ['early'] * 3 + ['late'] * 2})
            }
            with differential(DAY_WINDOW, sources) as run:
                assert run.relational.metrics().rows == 11

        def test_a_window_stops_at_the_edge_of_the_group_it_is_partitioned_by(self) -> None:
            """A start at the last hour of a day holds that hour on and no hour of the day after, which follows it on the axis and not in time."""
            from tests.differential import differential

            with differential(DAY_WINDOW, _day_sources([0, 0, 1, 0, 0, 0])) as run:
                assert run.result.objective == 1.0
                assert in_coordinate_order(run.result.primal('on')) == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (
                    'the start hour alone, exactly'
                )

    class TestAbsenceUnderAWindow:
        @pytest.mark.parametrize(
            'patch',
            [
                pytest.param({'variables.x.where': 'live'}, id='narrowed-operand'),
                pytest.param({}, id='dense-operand'),
            ],
        )
        def test_an_entity_whose_width_is_absent_has_no_window_and_no_row(self, patch: dict) -> None:
            """A missing-absent width with no row at an entity leaves its window undefined there, so y[a] is capped by no row (#2095)."""
            from tests.differential import differential

            with differential(override(ABSENT_WIDTH, **patch), _absent_widths(), lp=True) as run:
                assert run.relational.metrics().rows == 3
                assert run.result.objective == pytest.approx(30.0, rel=1e-9, abs=1e-9), 'y[a] at its bound'

        def test_a_window_over_only_absent_coordinates_is_zero_and_its_row_stands(self) -> None:
            """A width of 1 at the absent snapshot is an empty sum, so its row holds take[1] at 0 rather than dropping (#2092)."""
            from tests.differential import differential

            sources = {'t': [0, 1, 2, 3], 'usable': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [1.0, 0.0, 1.0, 1.0]})}
            with differential(_narrowed('sum_back(level, along=t, window=1)'), sources, lp=True) as run:
                assert run.relational.metrics().rows == 4
                assert run.result.objective == pytest.approx(0.0, rel=1e-9, abs=1e-9), 'every take capped'

        @pytest.mark.parametrize(
            'window',
            [
                pytest.param('sum_back(level, along=t, window=2)', id='acyclic'),
                pytest.param("sum_back(level, along=t, window=2, edge='wrap')", id='wrap'),
            ],
        )
        def test_an_absent_coordinate_the_window_reaches_is_a_zero_rather_than_a_dropped_row(self, window: str) -> None:
            """Absence stops at a reduction, so a window reaching one live coordinate is a row and every take is capped (#1059, #1060)."""
            from tests.differential import differential

            sources = {'t': [0, 1, 2, 3], 'usable': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [1.0, 0.0, 1.0, 1.0]})}
            with differential(_narrowed(window), sources, lp=True) as run:
                assert run.relational.metrics().rows == 4
                assert run.result.objective == pytest.approx(0.0, rel=1e-9, abs=1e-9), 'every take capped'

        def test_a_window_over_only_absent_terms_is_zero_and_its_row_stands(self) -> None:
            """The first two windows reach only absent x, an empty sum, so their rows stand and hold y[0] and y[1] at 0 (#2092)."""
            from tests.differential import differential

            sources = {'t': [0, 1, 2], 'live': pl.DataFrame({'t': [0, 1, 2], 'value': [False, False, True]})}
            with differential(ONLY_ABSENT, sources, lp=True) as run:
                assert run.relational.metrics().rows == 3
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'y[2] alone at its bound'

        def test_a_width_read_through_a_relation_that_maps_nothing_there_builds_no_row(self) -> None:
            """A coordinate in no group has no width, which is a window of nothing, so it holds no row and reaches its own bound (#1535)."""
            from tests.differential import differential

            sources = {
                't': [0, 1, 2, 3],
                'season': ['summer'],
                'season_of': pl.DataFrame({'t': [0, 1, 2], 'season': ['summer'] * 3}),
                'w': pl.DataFrame({'season': ['summer'], 'value': [2]}),
                'price': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [1.0, 1.0, 1.0, 1.0]}),
            }
            with differential(WIDTH_THROUGH_A_RELATION, sources, lp=True) as run:
                assert run.relational.metrics().rows == 3
                assert run.result.objective == pytest.approx(13.0, rel=1e-9, abs=1e-9), 'the last hour at its bound'

        def test_a_per_entity_window_over_only_absent_coordinates_keeps_that_entitys_row(self) -> None:
            """narrow's window at the absent snapshot reaches that coordinate alone, an empty sum, and its row holds take at 0 (#2092)."""
            from tests.differential import differential

            sources = {
                'g': ['narrow', 'wide'],
                't': [0, 1, 2, 3],
                'width': pl.DataFrame({'g': ['narrow', 'wide'], 'value': [1, 2]}),
                'usable': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [1.0, 0.0, 1.0, 1.0]}),
            }
            with differential(PER_ENTITY_ABSENT, sources, lp=True) as run:
                assert run.relational.metrics().rows == 8
                assert run.result.objective == pytest.approx(0.0, rel=1e-9, abs=1e-9), 'every take capped'


class TestRefusals:
    class TestTheWidthsAWindowRefuses:
        def test_a_negative_width_in_the_data_is_refused_on_both_lanes(self) -> None:
            """A width counts positions, so the data may hold none below zero, as a literal window=-2 is refused at load (#2048)."""
            from tests.differential import both_lanes_refuse

            sources = _up_time_sources(start=4, min_up=(3, -1))
            message = both_lanes_refuse(UP_TIME, sources, re.escape("parameter 'min_up' is the window of a sum_back"))
            assert 'holds -1.' in message, 'the refusal names the value'

        @pytest.mark.parametrize('width', ['0', '1.5', '-2'], ids=['zero', 'fractional', 'negative'])
        def test_a_literal_width_is_a_whole_number_of_positions(self, width: str) -> None:
            """Below one position there is no window, and a negative width keeps its sign to be refused (mathspec#222)."""
            with pytest.raises(sps.errors.LanguageError, match='must be a whole number of at least 1'):
                sps.check(_up_time(f'sum_back(started, along=t, window={width})'))


class TestEdgeCases:
    class TestHowFarAWindowReaches:
        def test_a_window_wider_than_the_axis_counts_each_position_once(self) -> None:
            """A cyclic window at least as wide as the axis is capped at the dimension and holds every position on, once."""
            from tests.differential import differential

            spec = _up_time("sum_back(started, along=t, window=min_up, edge='wrap')")
            with differential(spec, _up_time_sources(start=4, min_up=(7, 7))) as run:
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'every unit on in every period'

        @pytest.mark.parametrize(
            'w',
            [pytest.param(2, id='one-number'), pytest.param(pl.DataFrame({'value': [2]}), id='one-row-table')],
        )
        def test_a_width_with_no_dimensions_is_one_window_for_every_position(self, w: object) -> None:
            """A dimensionless int width reads as the literal window=2 does, given as one number or as a one-row table (#1891)."""
            from tests.differential import differential

            with differential(SCALAR_WIDTH, {'t': [1, 2, 3], 'w': w}) as run:
                assert run.result.objective == pytest.approx(2.0, rel=1e-9, abs=1e-9), 'one unit in every two positions'

    class TestAWindowPartitionedByAGroup:
        def test_a_window_width_may_be_read_per_group(self) -> None:
            """The width is read under the group's column, so the early day holds for one hour and the late day for three."""
            from tests.differential import differential

            spec = override(
                _within_its_day('sum_back(started, along=t, window=up, within=day_of[day])'),
                **{'parameters.up': {'dims': ['day'], 'dtype': 'int'}},
            )
            sources = _day_sources([0, 1, 0, 1, 0, 0]) | {
                'up': pl.DataFrame({'day': ['early', 'late'], 'value': [1, 3]})
            }
            with differential(spec, sources) as run:
                assert run.result.objective == 4.0
                assert in_coordinate_order(run.result.primal('on')) == [0.0, 1.0, 0.0, 1.0, 1.0, 1.0], (
                    'one hour of the early day and three of the late one, exactly'
                )

    class TestAbsenceUnderAWindow:
        """An absent coordinate a window reaches is a zero, and the row stands."""

        def test_an_operand_carrying_a_constant_owes_the_window_of_constants(self):
            """`x - p` puts a constant beside the variable in every lag, and each row owes the sum of its window's."""
            from tests.differential import differential
            from tests.oracle import pd

            data = {'t': [0, 1, 2, 3], 'p': pd.DataFrame({'t': [0, 1, 2, 3], 'value': [1.0, 2.0, 3.0, 4.0]})}
            with differential(CONSTANT_OPERAND, data) as run:
                assert run.oracle == pytest.approx(10.0), 'the optimum pays exactly the constants the windows owe'
                rows = run.model.constraints['w'].to_polars()
                rhs = sorted(rows.group_by('labels').agg(pl.col('rhs').first())['rhs'].to_list())
                assert rhs == [1.0, 3.0, 5.0, 7.0], 'each row owes its own window of constants, moved to the right'

        def test_a_window_over_an_operand_carrying_a_constant_builds_a_row_at_every_position(self) -> None:
            """`x - p` puts a constant beside the variable in every lag, so each row owes its window of constants: 1, 3, 5, 7."""
            from tests.differential import differential

            with differential(CONSTANT_OPERAND, {'t': [0, 1, 2, 3], 'p': [1.0, 2.0, 3.0, 4.0]}) as run:
                assert run.result.objective == pytest.approx(10.0, rel=1e-9, abs=1e-9), 'the sum of the constants owed'
                assert run.relational.metrics().rows == 4

        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param(
                    'sum((p + q) * 2 ** sum_back(a, along=s, window=w), over=t) <= 1',
                    3.0,
                    id='two-terms-share-the-window',
                ),
                pytest.param('sum(p * 2 ** sum_back(a, along=s, window=w), over=t) <= 1', 4.0, id='one-term'),
            ],
        )
        def test_a_power_of_a_window_whose_width_is_absent_has_no_term_there(
            self, expression: str, objective: float
        ) -> None:
            """w has no row at x, so the window is absent there, and 2 ** its empty sum must not put p or q in the row at x (#2323)."""
            from tests.differential import differential

            spec = override(POWER_OF_A_WINDOW, **{'constraints.c.expression': expression})
            with differential(spec, _power_sources()) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'p and q at x are free'

        def test_a_window_whose_every_width_is_zero_builds_its_rows_on_constants(self) -> None:
            """A per-entity width can be zero everywhere, a fleet with no committable unit, and then every window row is the empty sum 0 >= 0, which holds (#1306)."""
            from tests.differential import differential

            sources = {
                't': [0, 1, 2],
                'u': ['a', 'b'],
                'w': pl.DataFrame({'u': ['a', 'b'], 'value': [0, 0]}),
                'need': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 2.0, 3.0]}),
            }
            with differential(ZERO_WIDTHS, sources, lp=True) as run:
                assert run.relational.metrics().rows == 9
                assert run.result.objective == pytest.approx(6.0, rel=1e-9, abs=1e-9), 'the need, met and no more'
