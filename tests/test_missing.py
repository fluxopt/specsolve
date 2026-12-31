"""What a missing row means as each parameter or mapping declares it; the data gives a and leaves b out."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from tests.helpers import by_coordinate, in_coordinate_order, named_spec

if TYPE_CHECKING:
    from mathspec.spec import Spec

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


#: ``CAPPED`` with each entry given a kind, main or spare, by a mapping.
KINDED = override(
    CAPPED,
    [
        {
            'dimensions': {'kind': {'dtype': 'str', 'one_of': ['main', 'spare']}},
            'mappings': {'g': {'kind': {'dim': 'kind'}}},
        }
    ],
)

#: A cap over the members of ``connection``, whose missing row reads the kind its connection is given.
OVER_THE_MEMBERS = named_spec('missing_over_the_members')

#: ``KINDED`` with a missing cap read by the label its kind is given: 0 for spare, and 3 for the rest.
BY_KIND = override(
    KINDED, [{'parameters': {'cap': {'missing': {'by': 'g[kind]', 'fill': {'spare': 0}, 'otherwise': 3}}}}]
)

#: ``BY_KIND`` with spare read as absent and x built only where the data gave cap a row and ``on`` holds.
BY_KIND_GIVEN = override(
    BY_KIND,
    [
        {
            'parameters': {
                'cap': {'missing': {'by': 'g[kind]', 'fill': {'spare': 'absent'}, 'otherwise': 3}},
                'on': {'dims': ['g'], 'dtype': 'bool'},
            },
            'variables': {'x': {'where': 'cap AND on'}},
        }
    ],
)

#: ``BY_KIND`` over ``peer``, an alias of ``g``, so its missing row reads the kind ``g.kind`` gives.
BY_KIND_OF_AN_ALIAS = override(
    BY_KIND,
    [
        {
            'dimensions': {'peer': {'alias': 'g'}},
            'parameters': {
                'cap': {'dims': ['peer'], 'missing': {'by': 'peer[kind]', 'fill': {'spare': 0}, 'otherwise': 3}}
            },
            'variables': {'x': {'dims': ['peer']}},
            'constraints': {'c': {'dims': ['peer']}},
        }
    ],
)


def kinded_sources(kinds: dict[str, str], **more: object) -> dict[str, object]:
    """Entries a, b and any other *kinds* names, each it names of its kind, with a row of cap for a alone.

    A source in *more* replaces the one of its name, and ``None`` drops it.
    """
    sources = {
        'g': sorted({'a', 'b', *kinds}),
        'kind': ['main', 'spare'],
        'g.kind': pl.DataFrame({'g': list(kinds), 'kind': list(kinds.values())}),
        'cap': pl.DataFrame({'g': ['a'], 'value': [4.0]}),
        **more,
    }
    return {name: source for name, source in sources.items() if source is not None}


#: Three entries, each main, so each missing cap reads otherwise's value.
ALL_MAIN = {'a': 'main', 'b': 'main', 'c': 'main'}

#: ``KINDED`` with the cap limited to the entries that are ``on``.
LIMITED = override(KINDED, [{'parameters': {'on': {'dims': ['g'], 'dtype': 'bool'}, 'cap': {'where': 'on'}}}])


def limited_sources(cap: dict[str, float]) -> dict[str, object]:
    """Entries a, b and c, of which a and b are on, and b is spare, with the rows of *cap*."""
    return kinded_sources(
        {'a': 'main', 'b': 'spare', 'c': 'main'},
        on=pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [True, True, False]}),
        cap=pl.DataFrame({'g': list(cap), 'value': list(cap.values())}),
    )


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

    class TestAMissingRowReadByALabel:
        @pytest.mark.parametrize(
            ('patch', 'kinds', 'objective', 'x', 'why'),
            [
                pytest.param(
                    {
                        'parameters': {
                            'cap': {'missing': {'by': 'g[kind]', 'fill': {'spare': 0}, 'otherwise': 'refused'}}
                        }
                    },
                    {'a': 'main', 'b': 'spare'},
                    4.0,
                    [4.0, 0.0],
                    "b's kind is spare, and fill reads spare as 0, so cap[b] is 0 and holds x[b] there",
                    id='one-label-filled',
                ),
                pytest.param(
                    {'parameters': {'cap': {'missing': {'by': 'g[kind]', 'fill': {'spare': 1}, 'otherwise': 3}}}},
                    {'a': 'main', 'b': 'spare', 'c': 'main'},
                    8.0,
                    [4.0, 1.0, 3.0],
                    "b is spare and reads 1, c is main, which fill does not name, and reads otherwise's 3",
                    id='a-value-per-label-and-one-for-the-rest',
                ),
                pytest.param(
                    {
                        'parameters': {
                            'cap': {'missing': {'by': 'g[kind]', 'fill': {'spare': 'absent'}, 'otherwise': 'refused'}}
                        }
                    },
                    {'a': 'main', 'b': 'spare'},
                    14.0,
                    [4.0, 10.0],
                    'spare reads absent, so cap[b] is absent, the row of c at b drops, and x[b] runs to its bound of 10',
                    id='a-label-that-reads-absent',
                ),
                pytest.param(
                    {
                        'mappings': {'g': {'kind': {'dim': 'kind', 'missing': 'absent'}}},
                        'parameters': {'cap': {'missing': {'by': 'g[kind]', 'fill': {'spare': 0}, 'otherwise': 2}}},
                    },
                    {'a': 'main'},
                    6.0,
                    [4.0, 2.0],
                    "the mapping gives b no kind, so its missing row reads otherwise's 2",
                    id='a-key-with-no-label-reads-otherwise',
                ),
            ],
        )
        def test_a_missing_row_reads_the_value_its_label_is_given(
            self, patch: dict, kinds: dict[str, str], objective: float, x: list[float], why: str
        ) -> None:
            """A missing row reads what fill gives the label a mapping gives its coordinate, and otherwise's value past it."""
            from tests.differential import differential

            spec = override(KINDED, [patch])
            with differential(spec, kinded_sources(kinds)) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), why
                assert in_coordinate_order(run.result.primal('x')) == pytest.approx(x, rel=1e-9, abs=1e-9), why

        def test_a_missing_flag_reads_the_value_its_label_is_given(self) -> None:
            """b's kind is spare, which reads false, so the condition on b is false and x[b] is not built."""
            from tests.differential import differential

            spec = override(
                KINDED,
                [
                    {
                        'parameters': {
                            'cap': None,
                            'open': {
                                'dims': ['g'],
                                'dtype': 'bool',
                                'missing': {'by': 'g[kind]', 'fill': {'spare': False}, 'otherwise': True},
                            },
                        },
                        'variables': {'x': {'where': 'open'}},
                        'constraints': {'c': {'expression': 'x <= 7'}},
                    }
                ],
            )
            sources = kinded_sources(
                {'a': 'main', 'b': 'spare'}, cap=None, open=pl.DataFrame({'g': ['a'], 'value': [True]})
            )
            with differential(spec, sources) as run:
                assert run.result.objective == pytest.approx(7.0, rel=1e-9, abs=1e-9), 'x[a] alone, at 7'
                assert run.relational.metrics().columns == 1, 'x is built at a and not at b'

    class TestAMissingRowReadByALabelAfterAnUpdate:
        @pytest.mark.parametrize(
            ('spec', 'given', 'change'),
            [
                pytest.param(
                    BY_KIND,
                    kinded_sources(ALL_MAIN),
                    {'g.kind': pl.DataFrame({'g': ['a', 'b', 'c'], 'kind': ['main', 'spare', 'spare']})},
                    id='the-mapping-it-reads-the-label-from',
                ),
                pytest.param(
                    BY_KIND_GIVEN,
                    kinded_sources(
                        {'a': 'main', 'b': 'spare', 'c': 'main'},
                        on=pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [True, True, True]}),
                    ),
                    {'on': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [True, False, True]})},
                    id='another-parameter-while-it-is-kept',
                ),
                pytest.param(
                    BY_KIND_OF_AN_ALIAS,
                    kinded_sources(ALL_MAIN, cap=pl.DataFrame({'peer': ['a'], 'value': [4.0]})),
                    {'g.kind': pl.DataFrame({'g': ['a', 'b', 'c'], 'kind': ['main', 'spare', 'spare']})},
                    id='the-mapping-of-the-dimension-its-alias-reads',
                ),
            ],
        )
        def test_an_update_answers_what_a_fresh_build_answers(
            self, spec: Spec, given: dict[str, object], change: dict[str, object]
        ) -> None:
            """A missing row follows the mapping it reads a label from, and a bare name the rows the data gave, as at a build."""
            with sps.solve(spec, {**given, **change}) as reference, sps.build(spec, given) as model:
                model.solve()
                updated = model.update(change).solve()
                assert updated.objective == pytest.approx(reference.objective), 'the update reached a different optimum'

    class TestAParameterLimitedByAWhere:
        @pytest.mark.parametrize(
            ('patch', 'cap', 'x', 'why'),
            [
                pytest.param(
                    {},
                    {'a': 4.0, 'b': 3.0, 'c': 1.0},
                    {'a': 4.0, 'b': 3.0, 'c': 10.0},
                    'c is off, so its row of 1 is dropped and x[c] runs to its bound',
                    id='a-row-outside-is-dropped',
                ),
                pytest.param(
                    {},
                    {'a': 4.0, 'b': 3.0},
                    {'a': 4.0, 'b': 3.0, 'c': 10.0},
                    'c is off, so no row is asked for there',
                    id='no-row-is-asked-for-outside',
                ),
                pytest.param(
                    {'parameters': {'cap': {'missing': 'absent'}}},
                    {'a': 4.0, 'c': 1.0},
                    {'a': 4.0, 'b': 10.0, 'c': 10.0},
                    'b is on and has no row, which absent accepts, and the row of c is dropped',
                    id='absent-inside',
                ),
                pytest.param(
                    {'parameters': {'cap': {'missing': 2}}},
                    {'a': 4.0, 'c': 1.0},
                    {'a': 4.0, 'b': 2.0, 'c': 10.0},
                    'b is on and reads 2, and c is off and reads no value',
                    id='a-value-inside-alone',
                ),
                pytest.param(
                    {'parameters': {'cap': {'missing': 0}}},
                    {'a': 4.0, 'c': 1.0},
                    {'a': 4.0, 'b': 0.0, 'c': 10.0},
                    'b is on and reads 0, which c, absent, does not',
                    id='zero-inside-alone',
                ),
                pytest.param(
                    {'parameters': {'cap': {'missing': {'by': 'g[kind]', 'fill': {'spare': 1}, 'otherwise': 3}}}},
                    {'a': 4.0},
                    {'a': 4.0, 'b': 1.0, 'c': 10.0},
                    "b is on and reads its kind's 1, and c is off, so its kind's 3 is not read",
                    id='a-value-by-label-inside-alone',
                ),
                pytest.param(
                    {
                        'parameters': {
                            'cap': {'missing': {'by': 'g[kind]', 'fill': {'spare': 1}, 'otherwise': 'refused'}}
                        }
                    },
                    {'a': 4.0},
                    {'a': 4.0, 'b': 1.0, 'c': 10.0},
                    "c is off, so its kind's refused is not read",
                    id='a-label-that-reads-refused-outside',
                ),
                pytest.param(
                    {'parameters': {'cap': {'where': "g[kind] == 'main'"}}},
                    {'a': 4.0, 'b': 3.0, 'c': 1.0},
                    {'a': 4.0, 'b': 10.0, 'c': 1.0},
                    'b is spare, so its row is dropped',
                    id='a-condition-on-a-mapping',
                ),
                pytest.param(
                    {'parameters': {'cap': {'where': "g != 'b'"}}},
                    {'a': 4.0, 'b': 3.0, 'c': 1.0},
                    {'a': 4.0, 'b': 10.0, 'c': 1.0},
                    'the condition names b, so its row is dropped',
                    id='a-condition-on-the-labels',
                ),
                pytest.param(
                    {
                        'parameters': {'cap': {'missing': 0}},
                        'constraints': {'c': {'expression': 'x <= 12 / (1 + cap)'}},
                    },
                    {'a': 2.0, 'c': 1.0},
                    {'a': 4.0, 'b': 10.0, 'c': 10.0},
                    'b reads 0, which leaves 12 above its bound, and c has no row',
                    id='zero-inside-a-divisor',
                ),
                pytest.param(
                    {'parameters': {'cap': {'missing': 2}}, 'variables': {'x': {'where': 'cap'}}},
                    {'a': 4.0, 'c': 1.0},
                    {'a': 4.0},
                    'a bare name is true at a row the data gave, which the 2 of b is not and the dropped row of c is not',
                    id='a-bare-name',
                ),
                pytest.param(
                    {'assumptions': {'large': {'holds': 'NOT cap < 2'}}},
                    {'a': 4.0, 'b': 3.0, 'c': 1.0},
                    {'a': 4.0, 'b': 3.0, 'c': 10.0},
                    'the dropped row of c, which is under 2, is not tested',
                    id='an-assumption-on-it',
                ),
            ],
        )
        def test_the_condition_says_where_the_data_and_missing_are_read(
            self, patch: dict, cap: dict[str, float], x: dict[str, float], why: str
        ) -> None:
            """Where its ``where:`` is false a parameter is absent and its rows are dropped, and ``missing:`` applies where it is true (#2560)."""
            from tests.differential import differential

            with differential(override(LIMITED, [patch]), limited_sources(cap)) as run:
                assert by_coordinate(run.result.primal('x')) == pytest.approx(
                    {(g,): value for g, value in x.items()}, rel=1e-9, abs=1e-9
                ), why

        @pytest.mark.parametrize(
            ('missing', 'cap', 'expected'),
            [
                pytest.param('refused', {'a': 4.0, 'b': 3.0, 'c': 1.0}, {'a': 4.0, 'b': 3.0}, id='rows-of-the-data'),
                pytest.param(7, {'a': 4.0, 'c': 1.0}, {'a': 4.0, 'b': 7.0}, id='a-value-written-in'),
            ],
        )
        def test_an_expression_that_reads_it_has_no_row_outside(
            self, missing: str | float, cap: dict[str, float], expected: dict[str, float]
        ) -> None:
            """A read of the parameter gives the coordinates its condition admits, on both lanes (#2560)."""
            from tests.differential import at_a_point

            spec = override(LIMITED, [{'parameters': {'cap': {'missing': missing}}}])
            with at_a_point(spec, limited_sources(cap)) as read:
                assert by_coordinate(read('cap')) == {(g,): value for g, value in expected.items()}, (
                    'c is off, so the parameter has no value there'
                )

        def test_a_flag_is_false_outside(self) -> None:
            """A flag whose missing row reads true is false where its condition is false, though the data gives a true there (#2560)."""
            from tests.differential import differential

            patch = {
                'parameters': {'cap': None, 'free': {'dims': ['g'], 'dtype': 'bool', 'where': 'on', 'missing': True}},
                'variables': {'x': {'where': 'free'}},
                'constraints': {'c': {'expression': 'x <= 7'}},
            }
            sources = kinded_sources(
                {'a': 'main', 'b': 'main', 'c': 'main'},
                on=pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [True, True, False]}),
                free=pl.DataFrame({'g': ['a', 'c'], 'value': [False, True]}),
                cap=None,
            )
            with differential(override(LIMITED, [patch]), sources) as run:
                assert by_coordinate(run.result.primal('x')) == pytest.approx({('b',): 7.0}), (
                    'a gives false, b is on and reads true, and c is off'
                )

    class TestAParameterLimitedByAWhereAfterAnUpdate:
        @pytest.mark.parametrize(
            ('patch', 'more', 'change'),
            [
                pytest.param(
                    {},
                    {},
                    {'on': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [True, False, True]})},
                    id='the-flag-its-condition-reads',
                ),
                pytest.param(
                    {'parameters': {'cap': {'where': "g[kind] == 'main'"}}},
                    {},
                    {'g.kind': pl.DataFrame({'g': ['a', 'b', 'c'], 'kind': ['spare', 'main', 'main']})},
                    id='the-mapping-its-condition-reads',
                ),
                pytest.param(
                    {'parameters': {'cap': {'where': "g != 'b'"}}},
                    {},
                    {'cap': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [5.0, 6.0, 7.0]})},
                    id='its-own-rows',
                ),
                pytest.param(
                    {
                        'parameters': {'cap': {'missing': 2}, 'cost': {'dims': ['g']}},
                        'objective': {'expression': 'sum(cost * x)'},
                    },
                    {'cost': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [1.0, 2.0, 1.0]})},
                    {'cost': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [3.0, 1.0, 1.0]})},
                    id='another-parameter-while-it-is-kept',
                ),
                pytest.param(
                    {
                        'parameters': {
                            'cap': {'missing': 2, 'where': "g != 'd'"},
                            'open': {'dims': ['g'], 'dtype': 'bool'},
                        },
                        'variables': {'x': {'where': 'cap AND open'}},
                    },
                    {
                        'cap': pl.DataFrame({'g': ['a', 'c'], 'value': [4.0, 1.0]}),
                        'open': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [True, True, True]}),
                    },
                    {'open': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [False, True, True]})},
                    id='a-flag-beside-its-bare-name-while-it-is-kept',
                ),
            ],
        )
        def test_an_update_answers_what_a_fresh_build_answers(
            self, patch: dict, more: dict[str, object], change: dict[str, object]
        ) -> None:
            """An update of what a condition reads, of the parameter's rows or of another parameter gives the optimum of a new build (#2560)."""
            spec = override(LIMITED, [patch])
            given = {**limited_sources({'a': 4.0, 'b': 3.0, 'c': 1.0}), **more}
            with sps.solve(spec, {**given, **change}) as reference, sps.build(spec, given) as model:
                before = model.solve().objective
                updated = model.update(change).solve()
                assert reference.objective != pytest.approx(before), 'the update moves the optimum, or it tests nothing'
                assert updated.objective == pytest.approx(reference.objective), 'the update reached a different optimum'


class TestRefusals:
    class TestAParameterLimitedByAWhere:
        @pytest.mark.parametrize(
            ('cap', 'says'),
            [
                pytest.param({'a': 4.0, 'c': 1.0}, 'has no row at g=b. The spec', id='one'),
                pytest.param({'c': 1.0}, 'has no row at g=a, and 1 more coordinates have no row', id='two'),
            ],
        )
        def test_a_row_missing_inside_the_condition_is_refused_by_default(
            self, cap: dict[str, float], says: str
        ) -> None:
            """A row is asked for wherever the condition is true, and one outside it does not count towards them (#2560)."""
            from tests.differential import both_lanes_refuse

            both_lanes_refuse(LIMITED, limited_sources(cap), re.escape(f"parameter 'cap' {says}"))

        def test_the_row_named_is_the_first_in_label_order(self) -> None:
            """A large product is joined in no fixed order, and the refusal names the first coordinate at every build (#2560)."""
            steps, labels = range(200), [f'g{i:04d}' for i in range(1000)]
            spec = override(
                LIMITED,
                [
                    {
                        'dimensions': {'t': {'dtype': 'int'}},
                        'parameters': {
                            'on': {'dims': ['g', 't']},
                            'cap': {'dims': ['g', 't'], 'where': "g[kind] == 'main' AND on"},
                        },
                        'constraints': {'c': {'dims': ['g', 't']}},
                    }
                ],
            )
            sources = {
                'g': labels,
                't': steps,
                'kind': ['main', 'spare'],
                'g.kind': pl.DataFrame({'g': labels, 'kind': ['main', 'spare'] * 500}),
                'on': pl.DataFrame({'g': labels, 'value': True}).join(pl.DataFrame({'t': steps}), how='cross'),
                'cap': pl.DataFrame({'g': ['g0000'], 't': [0], 'value': [1.0]}),
            }
            with pytest.raises(sps.errors.DataError, match='has no row at g=g0000, t=1, and 99998 more'):
                sps.build(spec, sources)

    class TestAMissingRowReadByALabel:
        @pytest.mark.parametrize(
            ('patch', 'kinds', 'says'),
            [
                pytest.param(
                    {},
                    {'a': 'main', 'b': 'main'},
                    ["parameter 'cap' has no row at g=b", "its kind is 'main'", 'Give fill'],
                    id='a-label-fill-does-not-name',
                ),
                pytest.param(
                    {},
                    ALL_MAIN,
                    ["parameter 'cap' has no row at g=b, and 1 more with the same label", "its kind is 'main'"],
                    id='two-rows-with-one-label',
                ),
                pytest.param(
                    {'mappings': {'g': {'kind': {'dim': 'kind', 'missing': 'absent'}}}},
                    {'a': 'main'},
                    ["parameter 'cap' has no row at g=b", 'g gives no kind there'],
                    id='a-key-with-no-label',
                ),
            ],
        )
        def test_a_missing_row_whose_label_reads_refused_is_refused_with_its_label(
            self, patch: dict, kinds: dict[str, str], says: list[str]
        ) -> None:
            """A missing row whose label reads otherwise's refused is refused on both lanes, naming the coordinate and its label."""
            from tests.differential import both_lanes_refuse

            spec = override(
                KINDED,
                [
                    {
                        'parameters': {
                            'cap': {'missing': {'by': 'g[kind]', 'fill': {'spare': 0}, 'otherwise': 'refused'}}
                        }
                    },
                    patch,
                ],
            )
            message = both_lanes_refuse(spec, kinded_sources(kinds), re.escape(says[0]))
            for words in says[1:]:
                assert words in message, f'the refusal does not say {words!r}: {message}'


class TestEdgeCases:
    class TestAParameterLimitedByAWhere:
        def test_a_condition_on_the_members_limits_a_parameter_over_them(self) -> None:
            """A cap over the members of connection has a row at each pair it lists, and the row of a pair it does not list is dropped (#2560)."""
            from tests.differential import differential

            spec = override(
                OVER_THE_MEMBERS, [{'parameters': {'cap': {'missing': 2, 'where': 'connection[bus, generator]'}}}]
            )
            sources = {
                'generator': ['g1', 'g2'],
                'bus': ['a', 'b'],
                'kind': ['main', 'spare'],
                'connection': pl.DataFrame({'bus': ['a', 'b'], 'generator': ['g1', 'g2']}),
                'connection.kind': pl.DataFrame(
                    {'bus': ['a', 'b'], 'generator': ['g1', 'g2'], 'kind': ['main', 'spare']}
                ),
                'cap': pl.DataFrame({'bus': ['a', 'b'], 'generator': ['g1', 'g1'], 'value': [4.0, 1.0]}),
            }
            with differential(spec, sources) as run:
                assert by_coordinate(run.result.primal('x')) == pytest.approx(
                    {('a', 'g1'): 4.0, ('a', 'g2'): 10.0, ('b', 'g1'): 10.0, ('b', 'g2'): 2.0}
                ), 'the pairs listed read their row and the missing value, and the others have no cap'

        @pytest.mark.parametrize(
            ('on', 'missing', 'cap', 'objective'),
            [
                pytest.param(True, 'refused', 4.0, 8.0, id='true-reads-the-row'),
                pytest.param(False, 'refused', 4.0, 20.0, id='false-drops-the-row'),
                pytest.param(False, 'refused', None, 20.0, id='false-asks-for-no-row'),
                pytest.param(True, 3, None, 6.0, id='true-reads-the-missing-value'),
                pytest.param(False, 3, None, 20.0, id='false-reads-no-missing-value'),
            ],
        )
        def test_a_parameter_over_no_dimension_follows_its_condition(
            self, on: bool, missing: str | float, cap: float | None, objective: float
        ) -> None:
            """One value is limited as a table is: dropped where the condition is false, and asked for where it is true (#2560)."""
            from tests.differential import differential

            patch = {
                'parameters': {'on': {'dims': []}, 'cap': {'dims': [], 'missing': missing}},
            }
            rows = pl.DataFrame({'value': [] if cap is None else [cap]}, schema={'value': pl.Float64})
            sources = kinded_sources({'a': 'main', 'b': 'main'}, on=on, cap=rows)
            with differential(override(LIMITED, [patch]), sources) as run:
                assert run.result.objective == pytest.approx(objective), (
                    'x is at most 10 at a and at b, and the cap where it is on'
                )

        def test_a_parameter_over_no_dimension_and_with_no_condition_reads_its_missing_value(self) -> None:
            """An empty table leaves the one value to ``missing:`` where the parameter has no ``where:`` either (#2563)."""
            from tests.differential import differential

            patch = {'parameters': {'cap': {'dims': [], 'missing': 3}}}
            rows = pl.DataFrame({'value': []}, schema={'value': pl.Float64})
            with differential(override(KINDED, [patch]), kinded_sources({'a': 'main', 'b': 'main'}, cap=rows)) as run:
                assert run.result.objective == pytest.approx(6.0), 'x is at most 3 at a and at b'

        def test_a_parameter_over_no_dimension_with_no_row_where_its_condition_holds_is_refused(self) -> None:
            """The refusal of the one value a true condition asks for names no coordinate (#2560)."""
            from tests.differential import both_lanes_refuse

            patch = {'parameters': {'on': {'dims': []}, 'cap': {'dims': []}}}
            rows = pl.DataFrame({'value': []}, schema={'value': pl.Float64})
            sources = kinded_sources({'a': 'main', 'b': 'main'}, on=True, cap=rows)
            both_lanes_refuse(
                override(LIMITED, [patch]), sources, re.escape("parameter 'cap' has no row at its one coordinate")
            )

        @pytest.mark.parametrize(
            ('missing', 'rows'),
            [
                pytest.param('refused', [('a', 0, 4.0), ('a', 1, 5.0)], id='each-row-given'),
                pytest.param(5, [('a', 0, 4.0), ('b', 0, 1.0), ('b', 1, 1.0)], id='a-value-written-in'),
            ],
        )
        def test_a_condition_over_some_of_its_dimensions_limits_it_over_all(
            self, missing: str | float, rows: list[tuple[str, int, float]]
        ) -> None:
            """A condition on g admits each step of an entry that is on, and none of one that is off (#2560)."""
            from tests.differential import differential

            patch = {
                'dimensions': {'t': {'dtype': 'int'}},
                'parameters': {'cap': {'dims': ['g', 't'], 'missing': missing}},
                'variables': {'x': {'dims': ['g', 't']}},
                'constraints': {'c': {'dims': ['g', 't']}},
            }
            sources = kinded_sources(
                {'a': 'main', 'b': 'main'},
                t=[0, 1],
                on=pl.DataFrame({'g': ['a', 'b'], 'value': [True, False]}),
                cap=pl.DataFrame(rows, schema=['g', 't', 'value'], orient='row'),
            )
            with differential(override(LIMITED, [patch]), sources) as run:
                assert by_coordinate(run.result.primal('x')) == pytest.approx(
                    {('a', '0'): 4.0, ('a', '1'): 5.0, ('b', '0'): 10.0, ('b', '1'): 10.0}
                ), 'a is capped at both steps, and b, which is off, at neither'

    class TestAMissingRowReadByALabel:
        def test_a_missing_row_of_a_parameter_over_the_members_reads_the_label_of_its_tuple(self) -> None:
            """cap is over the members of connection, and the pair (b, g1) reads its connection's kind, spare, as 0."""
            sources = {
                'generator': ['g1'],
                'bus': ['a', 'b', 'c'],
                'kind': ['main', 'spare'],
                'connection': pl.DataFrame({'bus': ['a', 'b'], 'generator': ['g1', 'g1']}),
                'connection.kind': pl.DataFrame(
                    {'bus': ['a', 'b'], 'generator': ['g1', 'g1'], 'kind': ['main', 'spare']}
                ),
                'cap': pl.DataFrame({'bus': ['a'], 'generator': ['g1'], 'value': [4.0]}),
            }
            with sps.solve(OVER_THE_MEMBERS, sources) as result:
                assert result.objective == pytest.approx(9.0, rel=1e-9, abs=1e-9), 'a at its row, b at 0, c at 5'
                assert by_coordinate(result.primal('x')) == pytest.approx(
                    {('a', 'g1'): 4.0, ('b', 'g1'): 0.0, ('c', 'g1'): 5.0}, rel=1e-9, abs=1e-9
                ), "a reads its row, b its connection's spare as 0, and c, on no connection, otherwise's 5"
