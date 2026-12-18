"""``sum(x, over=c, by=r[l, m])``: one grouping onto a pair of dimensions, the empty combination and the declared order."""

from __future__ import annotations

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from tests.helpers import by_coordinate, named_spec

PLACEMENT = named_spec('group_onto_a_pair_placement')

#: The placement model with a headroom at each (bus, technology) the objective rewards.
HEADROOM = override(
    PLACEMENT, [{'variables': {'headroom': {'dims': ['bus', 'technology'], 'bounds': {'lower': 0, 'upper': 100}}}}]
)


def placement_sources(**replaced: object) -> dict[str, object]:
    """Four generators on (a, wind), (a, sun), (b, wind) and (b, wind), so no generator stands at (b, sun)."""
    return {
        'cost': pl.DataFrame({'generator': ['g1', 'g2', 'g3', 'g4'], 'value': [1.0, 2.0, 3.0, 4.0]}),
        'limit': limit(10.0, 5.0, 7.0, 1.0),
        'demand': 20.0,
        'generator': pl.DataFrame({'generator': ['g1', 'g2', 'g3', 'g4']}),
        'gen_placement': pl.DataFrame(
            {
                'generator': ['g1', 'g2', 'g3', 'g4'],
                'bus': ['a', 'a', 'b', 'b'],
                'technology': ['wind', 'sun', 'wind', 'wind'],
            }
        ),
        'bus': ['a', 'b'],
        'technology': ['wind', 'sun'],
    } | replaced


def limit(a_wind: float, a_sun: float, b_wind: float, b_sun: float) -> pl.DataFrame:
    """The limit at each (bus, technology)."""
    return pl.DataFrame(
        {
            'bus': ['a', 'a', 'b', 'b'],
            'technology': ['wind', 'sun', 'wind', 'sun'],
            'value': [a_wind, a_sun, b_wind, b_sun],
        }
    )


class TestContract:
    class TestAGroupingOntoTwoDimensions:
        def test_grouping_onto_two_dimensions_agrees_across_the_lanes(self) -> None:
            """(a, wind) caps g1 at 10 and (a, sun) g2 at 5, and the cheaper g3 takes the rest of the 20 from the pair it shares with g4."""
            from tests.differential import differential

            with differential(PLACEMENT, placement_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(35.0, rel=1e-9, abs=1e-9), 'the lanes reach 35'
                assert by_coordinate(run.result.primal('p')) == pytest.approx(
                    {('g1',): 10.0, ('g2',): 5.0, ('g3',): 5.0, ('g4',): 0.0}, rel=1e-9, abs=1e-9
                ), 'g3 takes the rest and the dearer g4 nothing'

        def test_a_pullback_reads_a_two_column_slot_at_each_generator(self) -> None:
            """at() is the adjoint, each generator's own limit, so g3 and g4 each take (b, wind)'s 7 and the dearest serves the rest."""
            from tests.differential import differential

            spec = override(
                PLACEMENT,
                [
                    {
                        'constraints': {
                            'technology_at_bus': {
                                'dims': ['generator'],
                                'expression': 'p <= at(limit, by=gen_placement[bus, technology])',
                            }
                        }
                    }
                ],
            )
            with differential(spec, placement_sources(demand=24.0), lp=True) as run:
                assert run.result.objective == pytest.approx(49.0, rel=1e-9, abs=1e-9), 'the lanes reach 49'
                assert by_coordinate(run.result.primal('p')) == pytest.approx(
                    {('g1',): 10.0, ('g2',): 5.0, ('g3',): 7.0, ('g4',): 2.0}, rel=1e-9, abs=1e-9
                ), 'g3 at its own limit of 7 and g4 serving the rest'

        def test_a_call_walks_one_table_and_says_so(self) -> None:
            """A pair of dimensions comes from one relation's two columns, not from two relations."""
            two_tables = {
                'relations': {'gen_bus': {'key': 'generator', 'values': 'bus'}},
                'constraints': {
                    'technology_at_bus': {'expression': 'sum(p, over=generator, by=[gen_placement, gen_bus]) <= limit'}
                },
            }
            with pytest.raises(sps.errors.SchemaError, match='takes columns of one relation'):
                sps.check(override(PLACEMENT, [two_tables]))


class TestEdgeCases:
    class TestAnEmptyCombination:
        def test_a_combination_no_member_lands_on_is_a_group_of_nothing(self) -> None:
            """(b, sun) has no generator, so tightening its limit to zero binds nothing and changes no answer on either lane."""
            from tests.differential import differential

            with differential(PLACEMENT, placement_sources(limit=limit(10.0, 5.0, 7.0, 0.0)), lp=True) as run:
                assert run.result.objective == pytest.approx(35.0, rel=1e-9, abs=1e-9), (
                    'the same 35 as under a limit of 1 there'
                )

        def test_an_empty_combination_does_not_take_its_row_with_it(self) -> None:
            """A row whose group is empty and whose other terms are not is still a row, so headroom at (b, sun) is 1 and not 100."""
            from tests.differential import differential

            spec = override(
                HEADROOM,
                [
                    {
                        'constraints': {
                            'technology_at_bus': {
                                'expression': 'sum(p, over=generator, by=gen_placement[bus, technology]) + headroom <= limit'
                            }
                        },
                        'objective': {
                            'expression': 'sum(p * cost, over=generator) - sum(sum(headroom, over=bus), over=technology)'
                        },
                    }
                ],
            )
            with differential(spec, placement_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(32.0, rel=1e-9, abs=1e-9), 'the lanes reach 32'
                assert by_coordinate(run.result.primal('headroom')) == pytest.approx(
                    {('a', 'sun'): 0.0, ('a', 'wind'): 0.0, ('b', 'sun'): 1.0, ('b', 'wind'): 2.0}, rel=1e-9, abs=1e-9
                ), 'the limit of (b, sun) caps its headroom with no generator in its row'

        def test_a_constant_grouped_onto_an_empty_combination_is_an_empty_sum(self) -> None:
            """(b, sun) has no generator, so the bonus grouped there is a zero rather than a gap that refuses the row."""
            from tests.differential import differential

            spec = override(
                HEADROOM,
                [
                    {
                        'parameters': {'bonus': {'dims': ['generator']}},
                        'constraints': {
                            'technology_at_bus': {
                                'expression': 'headroom <= limit - sum(bonus, over=generator, by=gen_placement[bus, technology])'
                            }
                        },
                        'objective': {'expression': 'sum(p * cost, over=generator) - sum(headroom)'},
                    }
                ],
            )
            sources = placement_sources(
                demand=0.0, bonus=pl.DataFrame({'generator': ['g1', 'g2', 'g3', 'g4'], 'value': [1.0, 1.0, 1.0, 1.0]})
            )
            with differential(spec, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(-19.0, rel=1e-9, abs=1e-9), 'the lanes reach -19'
                assert by_coordinate(run.result.primal('headroom')) == pytest.approx(
                    {('a', 'sun'): 4.0, ('a', 'wind'): 9.0, ('b', 'sun'): 1.0, ('b', 'wind'): 5.0}, rel=1e-9, abs=1e-9
                ), 'each limit less the bonus grouped onto it, none at (b, sun)'
