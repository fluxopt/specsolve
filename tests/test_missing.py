"""What a missing row means as each parameter or mapping declares it; the data gives a and leaves b out."""

from __future__ import annotations

import re

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from tests.helpers import named_spec

#: Two entries capped by a parameter, each at most 10.
CAPPED = named_spec(
    'over_g',
    {
        'parameters': {'cap': {'dims': ['g']}},
        'constraints': {'c': {'dims': ['g'], 'expression': 'x <= cap'}},
        'objective': {'sense': 'maximize'},
    },
)


def capped_sources(cap: float | bool = 4.0) -> dict[str, object]:
    """Entries a and b, with a row of cap for a alone."""
    return {'g': ['a', 'b'], 'cap': pl.DataFrame({'g': ['a'], 'value': [cap]})}


class TestContract:
    class TestWhatAMissingRowMeans:
        def test_a_parameter_short_of_a_row_is_refused_by_default_and_the_coordinate_is_named(self) -> None:
            """With no missing value every coordinate needs a row, and the refusal names the declarations that accept the gap."""
            from tests.differential import both_lanes_refuse

            message = both_lanes_refuse(CAPPED, capped_sources(), re.escape("parameter 'cap' has no row at g=b"))
            assert 'missing: absent' in message, (
                f'the refusal names `missing: absent`, which accepts the gap: {message}'
            )

        @pytest.mark.parametrize(
            ('patch', 'cap', 'objective'),
            [
                pytest.param({}, 4.0, 14.0, id='absent-constant-side-drops-the-row'),
                pytest.param(
                    {
                        'variables': {'x': {'bounds': {'lower': 0, 'upper': 'cap'}}},
                        'constraints': {'c': {'expression': 'x <= 7'}},
                    },
                    4.0,
                    11.0,
                    id='absent-bound-leaves-that-side-open',
                ),
                pytest.param(
                    {'constraints': {'c': {'expression': 'x <= 12 / cap'}}},
                    3.0,
                    14.0,
                    id='absent-divisor-drops-the-row',
                ),
                pytest.param(
                    {'constraints': {'c': {'dims': [], 'expression': 'sum(cap * x, over=g) <= 6'}}},
                    2.0,
                    13.0,
                    id='absent-coefficient-is-one-term-fewer',
                ),
                pytest.param(
                    {'constraints': {'c': {'dims': [], 'expression': 'sum(x, over=g) <= sum(cap, over=g)'}}},
                    4.0,
                    4.0,
                    id='absent-term-on-a-constant-side-is-not-owed',
                ),
            ],
        )
        def test_an_absent_row_is_absence_in_every_position(self, patch: dict, cap: float, objective: float) -> None:
            """Declared absent, b's missing row is absence whatever position reads it, so b runs to whatever is left."""
            from tests.differential import differential

            spec = override(CAPPED, [{'parameters': {'cap': {'missing': 'absent'}}}, patch])
            with differential(spec, capped_sources(cap)) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'b takes what is left'

        @pytest.mark.parametrize(
            ('patch', 'objective'),
            [
                pytest.param({'parameters': {'cap': {'missing': 2.5}}}, 6.5, id='a-value-on-a-constant-side'),
                pytest.param(
                    {'parameters': {'cap': {'missing': 5.0}}, 'variables': {'x': {'where': 'cap > 3'}}},
                    9.0,
                    id='a-comparison-reads-it',
                ),
                pytest.param(
                    {'parameters': {'cap': {'missing': 5.0}}, 'variables': {'x': {'where': 'cap'}}},
                    4.0,
                    id='a-bare-name-asks-for-a-row',
                ),
            ],
        )
        def test_a_missing_row_reads_as_the_declared_value_wherever_a_value_is_read(
            self, patch: dict, objective: float
        ) -> None:
            """A declared value stands in for b's row, but a bare name in a where still asks whether the data has one."""
            from tests.differential import differential

            with differential(override(CAPPED, [patch]), capped_sources()) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'b reads the declared value'
                )

        def test_a_mapping_short_of_a_key_is_refused_by_default_and_the_key_is_named(self) -> None:
            """A mapping with no missing value has a row for every key, so a unit on no bus is refused on both lanes."""
            from tests.differential import both_lanes_refuse

            spec = override(
                CAPPED,
                [
                    {
                        'dimensions': {'bus': {'dtype': 'str'}},
                        'mappings': {'g': {'bus': {'dim': 'bus'}}},
                        'parameters': {'cap': None, 'load': {'dims': ['bus']}},
                        'constraints': {'c': {'dims': ['bus'], 'expression': 'sum(x, over=g, by=g[bus]) <= load'}},
                    }
                ],
            )
            sources = {
                'g': ['a', 'b'],
                'bus': ['n'],
                'g.bus': pl.DataFrame({'g': ['a'], 'bus': ['n']}),
                'load': pl.DataFrame({'bus': ['n'], 'value': [4.0]}),
            }
            both_lanes_refuse(spec, sources, re.escape("mapping 'g.bus' has no row at g=b"))

        def test_a_bool_that_declares_true_admits_where_the_data_has_no_row(self) -> None:
            """A bare bool name reads its value, so a missing value of true keeps b and the data's false drops a."""
            from tests.differential import differential

            spec = override(
                CAPPED,
                [
                    {
                        'parameters': {'cap': {'dims': ['g'], 'dtype': 'bool', 'missing': True}},
                        'variables': {'x': {'where': 'cap'}},
                        'constraints': {'c': {'expression': 'x <= 7'}},
                    }
                ],
            )
            with differential(spec, capped_sources(False)) as run:
                assert run.result.objective == pytest.approx(7.0, rel=1e-9, abs=1e-9), 'b alone, at 7'

        def test_a_missing_zero_that_leaves_a_row_no_variable_still_binds_its_constant_side(self) -> None:
            """At b the term x * cap reads 0 * x, so the row is 0 == 3 and the model is infeasible rather than a row short (#2314)."""
            spec = override(
                CAPPED, [{'parameters': {'cap': {'missing': 0}}, 'constraints': {'c': {'expression': 'x * cap == 3'}}}]
            )
            with sps.solve(spec, capped_sources(1.0)) as result:
                assert result.metrics.rows == 2, 'a row at a and a row at b'
                assert result.termination_condition == 'infeasible'


class TestRefusals:
    class TestWhatAMissingRowMeans:
        def test_a_missing_row_read_by_a_mapping_is_refused_until_it_is_built(self) -> None:
            """A missing row read by the label a mapping gives its coordinate is language the engine does not build yet, so it is refused by name."""
            spec = override(
                CAPPED,
                [
                    {
                        'dimensions': {'kind': {'dtype': 'str', 'one_of': ['main', 'spare']}},
                        'mappings': {'g': {'kind': {'dim': 'kind'}}},
                        'parameters': {
                            'cap': {'missing': {'by': 'g[kind]', 'fill': {'spare': 0}, 'otherwise': 'refused'}}
                        },
                    }
                ],
            )
            with pytest.raises(
                sps.errors.LanguageError, match=re.escape("parameter 'cap' reads a missing row by a mapping")
            ) as refused:
                sps.check(spec)
            assert 'plain missing:' in str(refused.value), 'the refusal names the entry that is built'

        def test_a_bound_read_through_a_mapping_is_refused_until_it_is_built(self) -> None:
            """A bound that reads a parameter through a mapping is language the engine does not build yet, so it is refused by name."""
            spec = override(
                CAPPED,
                [
                    {
                        'dimensions': {'kind': {'dtype': 'str'}},
                        'mappings': {'g': {'kind': {'dim': 'kind'}}},
                        'parameters': {'cap': None, 'limit': {'dims': ['kind']}},
                        'variables': {'x': {'bounds': {'lower': 0, 'upper': 'at(limit, by=g[kind])'}}},
                        'constraints': {'c': None},
                    }
                ],
            )
            with pytest.raises(
                sps.errors.LanguageError, match=re.escape("variable 'x' reads its upper bound through a table")
            ) as refused:
                sps.check(spec)
            assert 'write it as a constraint' in str(refused.value), 'the refusal names the rewrite'

        def test_a_lookup_that_fills_where_it_reads_nothing_is_refused_until_it_is_built(self) -> None:
            """A lookup that fills where it reads nothing is language the engine does not build yet, so it is refused by name."""
            spec = override(
                CAPPED,
                [
                    {
                        'dimensions': {'kind': {'dtype': 'str'}},
                        'mappings': {'g': {'kind': {'dim': 'kind', 'missing': 'absent'}}},
                        'parameters': {'limit': {'dims': ['kind']}},
                        'constraints': {'c': {'expression': 'x <= at(limit, by=g[kind], missing=0)'}},
                    }
                ],
            )
            with pytest.raises(
                sps.errors.LanguageError, match=re.escape("a lookup through 'g' fills where it reads nothing")
            ) as refused:
                sps.check(spec)
            assert 'missing:' in str(refused.value), 'the refusal names the entry that fills'
