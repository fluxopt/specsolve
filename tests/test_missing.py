"""What a missing row means as each parameter or mapping declares it; the data gives a and leaves b out."""

from __future__ import annotations

import re

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import by_coordinate, in_coordinate_order, override, spec_mapping

#: Two entries capped by a parameter, each at most 10.
CAPPED = spec_mapping("""
dimensions:
  f: {dtype: str}
parameters:
  cap: {dims: [f]}
variables:
  x: {dims: [f], bounds: {lower: 0, upper: 10}}
constraints:
  c: {dims: [f], expression: x <= cap}
objective: {sense: maximize, expression: sum(x)}
""")


def capped_sources(cap: float | bool = 4.0) -> dict[str, object]:
    """Entries a and b, with a row of cap for a alone."""
    return {'f': ['a', 'b'], 'cap': pl.DataFrame({'f': ['a'], 'value': [cap]})}


#: ``CAPPED`` with each entry given a kind, main or spare, by a mapping.
KINDED = override(
    CAPPED, **{'dimensions.kind': {'dtype': 'str', 'one_of': ['main', 'spare']}, 'mappings.f.kind': {'dim': 'kind'}}
)

#: A cap over the members of ``connection``, whose missing row reads the kind its connection is given.
OVER_THE_MEMBERS = spec_mapping("""
dimensions:
  generator: {dtype: str}
  bus: {dtype: str}
  kind: {dtype: str, one_of: [main, spare]}
  connection: {over: [bus, generator], missing: absent}
mappings:
  connection: {kind: {dim: kind}}
parameters:
  cap: {dims: [bus, generator], missing: {by: 'connection[kind]', fill: {spare: 0}, otherwise: 5}}
variables:
  x: {dims: [bus, generator], bounds: {lower: 0, upper: 10}}
constraints:
  c: {dims: [bus, generator], expression: x <= cap}
objective: {sense: maximize, expression: sum(x)}
""")

#: A unit's missing capacity read by the label its kind is given: 3 for main, and 0 for spare.
BY_KIND = spec_mapping("""
dimensions:
  f: {dtype: str}
  kind: {dtype: str, one_of: [main, spare]}
mappings:
  f: {kind: {dim: kind}}
parameters:
  cap: {dims: [f], missing: {by: 'f[kind]', fill: {spare: 0}, otherwise: 3}}
  w: {dims: [f]}
variables:
  x: {dims: [f], bounds: {lower: 0, upper: 10}}
constraints:
  c: {dims: [f], expression: x <= cap}
objective: {sense: maximize, expression: sum(x * w)}
""")

#: ``BY_KIND`` with spare read as absent and x built only where the data gave cap a row and ``on`` holds.
BY_KIND_GIVEN = override(
    BY_KIND,
    **{
        'parameters.cap.missing': {'by': 'f[kind]', 'fill': {'spare': 'absent'}, 'otherwise': 3},
        'parameters.on': {'dims': ['f'], 'dtype': 'bool'},
        'variables.x.where': 'cap AND on',
    },
)


def kinded_sources(kinds: dict[str, str]) -> dict[str, object]:
    """Entries a, b and any other *kinds* names, each it names of its kind, with a row of cap for a alone."""
    return {
        'f': sorted({'a', 'b', *kinds}),
        'kind': ['main', 'spare'],
        'f.kind': pl.DataFrame({'f': list(kinds), 'kind': list(kinds.values())}),
        'cap': pl.DataFrame({'f': ['a'], 'value': [4.0]}),
    }


def by_kind_sources(**more: pl.DataFrame) -> dict[str, object]:
    """Every unit main, so each missing capacity reads 3, and cap given at a alone."""
    return {
        'f': ['a', 'b', 'c'],
        'kind': ['main', 'spare'],
        'f.kind': pl.DataFrame({'f': ['a', 'b', 'c'], 'kind': ['main', 'main', 'main']}),
        'cap': pl.DataFrame({'f': ['a'], 'value': [4.0]}),
        'w': pl.DataFrame({'f': ['a', 'b', 'c'], 'value': [1.0, 1.0, 1.0]}),
        **more,
    }


class TestContract:
    class TestWhatAMissingRowMeans:
        def test_a_parameter_short_of_a_row_is_refused_by_default_and_the_coordinate_is_named(self) -> None:
            """With no missing value every coordinate needs a row, and the refusal names the declarations that accept the gap."""
            from tests.differential import both_lanes_refuse

            message = both_lanes_refuse(CAPPED, capped_sources(), re.escape("parameter 'cap' has no row at f=b"))
            assert 'missing: absent' in message, (
                f'the refusal names `missing: absent`, which accepts the gap: {message}'
            )

        @pytest.mark.parametrize(
            ('patch', 'cap', 'objective'),
            [
                pytest.param({}, 4.0, 14.0, id='absent-constant-side-drops-the-row'),
                pytest.param(
                    {'variables.x.bounds': {'lower': 0, 'upper': 'cap'}, 'constraints.c.expression': 'x <= 7'},
                    4.0,
                    11.0,
                    id='absent-bound-leaves-that-side-open',
                ),
                pytest.param(
                    {'constraints.c.expression': 'x <= 12 / cap'}, 3.0, 14.0, id='absent-divisor-drops-the-row'
                ),
                pytest.param(
                    {'constraints.c': {'dims': [], 'expression': 'sum(cap * x, over=f) <= 6'}},
                    2.0,
                    13.0,
                    id='absent-coefficient-is-one-term-fewer',
                ),
                pytest.param(
                    {'constraints.c': {'dims': [], 'expression': 'sum(x, over=f) <= sum(cap, over=f)'}},
                    4.0,
                    4.0,
                    id='absent-term-on-a-constant-side-is-not-owed',
                ),
            ],
        )
        def test_an_absent_row_is_absence_in_every_position(self, patch: dict, cap: float, objective: float) -> None:
            """Declared absent, b's missing row is absence whatever position reads it, so b runs to whatever is left."""
            from tests.differential import differential

            spec = override(CAPPED, **{'parameters.cap.missing': 'absent', **patch})
            with differential(spec, capped_sources(cap)) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'b takes what is left'

        @pytest.mark.parametrize(
            ('patch', 'objective'),
            [
                pytest.param({'parameters.cap.missing': 2.5}, 6.5, id='a-value-on-a-constant-side'),
                pytest.param(
                    {'parameters.cap.missing': 5.0, 'variables.x.where': 'cap > 3'}, 9.0, id='a-comparison-reads-it'
                ),
                pytest.param(
                    {'parameters.cap.missing': 5.0, 'variables.x.where': 'cap'}, 4.0, id='a-bare-name-asks-for-a-row'
                ),
            ],
        )
        def test_a_missing_row_reads_as_the_declared_value_wherever_a_value_is_read(
            self, patch: dict, objective: float
        ) -> None:
            """A declared value stands in for b's row, but a bare name in a where still asks whether the data has one."""
            from tests.differential import differential

            with differential(override(CAPPED, **patch), capped_sources()) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'b reads the declared value'
                )

        def test_a_mapping_short_of_a_key_is_refused_by_default_and_the_key_is_named(self) -> None:
            """A mapping with no missing value has a row for every key, so a unit on no bus is refused on both lanes."""
            from tests.differential import both_lanes_refuse

            spec = override(
                CAPPED,
                **{
                    'dimensions.bus': {'dtype': 'str'},
                    'mappings.f.bus': {'dim': 'bus'},
                    'parameters': {'load': {'dims': ['bus']}},
                    'constraints.c': {'dims': ['bus'], 'expression': 'sum(x, over=f, by=f[bus]) <= load'},
                },
            )
            sources = {
                'f': ['a', 'b'],
                'bus': ['n'],
                'f.bus': pl.DataFrame({'f': ['a'], 'bus': ['n']}),
                'load': pl.DataFrame({'bus': ['n'], 'value': [4.0]}),
            }
            both_lanes_refuse(spec, sources, re.escape("mapping 'f.bus' has no row at f=b"))

        def test_a_bool_that_declares_true_admits_where_the_data_has_no_row(self) -> None:
            """A bare bool name reads its value, so a missing value of true keeps b and the data's false drops a."""
            from tests.differential import differential

            spec = override(
                CAPPED,
                **{
                    'parameters.cap': {'dims': ['f'], 'dtype': 'bool', 'missing': True},
                    'variables.x.where': 'cap',
                    'constraints.c.expression': 'x <= 7',
                },
            )
            with differential(spec, capped_sources(False)) as run:
                assert run.result.objective == pytest.approx(7.0, rel=1e-9, abs=1e-9), 'b alone, at 7'

        def test_a_missing_zero_that_leaves_a_row_no_variable_still_binds_its_constant_side(self) -> None:
            """At b the term x * cap reads 0 * x, so the row is 0 == 3 and the model is infeasible rather than a row short (#2314)."""
            spec = override(CAPPED, **{'parameters.cap.missing': 0, 'constraints.c.expression': 'x * cap == 3'})
            with sps.solve(spec, capped_sources(1.0)) as result:
                assert result.metrics.rows == 2, 'a row at a and a row at b'
                assert result.termination_condition == 'infeasible'

    class TestAMissingRowReadByALabel:
        @pytest.mark.parametrize(
            ('patch', 'kinds', 'objective', 'x', 'why'),
            [
                pytest.param(
                    {'parameters.cap.missing': {'by': 'f[kind]', 'fill': {'spare': 0}, 'otherwise': 'refused'}},
                    {'a': 'main', 'b': 'spare'},
                    4.0,
                    [4.0, 0.0],
                    "b's kind is spare, and fill reads spare as 0, so cap[b] is 0 and holds x[b] there",
                    id='one-label-filled',
                ),
                pytest.param(
                    {'parameters.cap.missing': {'by': 'f[kind]', 'fill': {'spare': 1}, 'otherwise': 3}},
                    {'a': 'main', 'b': 'spare', 'c': 'main'},
                    8.0,
                    [4.0, 1.0, 3.0],
                    "b is spare and reads 1, c is main, which fill does not name, and reads otherwise's 3",
                    id='a-value-per-label-and-one-for-the-rest',
                ),
                pytest.param(
                    {'parameters.cap.missing': {'by': 'f[kind]', 'fill': {'spare': 'absent'}, 'otherwise': 'refused'}},
                    {'a': 'main', 'b': 'spare'},
                    14.0,
                    [4.0, 10.0],
                    'spare reads absent, so cap[b] is absent, the row of c at b drops, and x[b] runs to its bound of 10',
                    id='a-label-that-reads-absent',
                ),
                pytest.param(
                    {
                        'mappings.f.kind': {'dim': 'kind', 'missing': 'absent'},
                        'parameters.cap.missing': {'by': 'f[kind]', 'fill': {'spare': 0}, 'otherwise': 2},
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

            spec = override(KINDED, **patch)
            with differential(spec, kinded_sources(kinds)) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), why
                assert in_coordinate_order(run.result.primal('x')) == pytest.approx(x, rel=1e-9, abs=1e-9), why

        def test_a_missing_flag_reads_the_value_its_label_is_given(self) -> None:
            """b's kind is spare, which reads false, so the condition on b is false and x[b] is not built."""
            from tests.differential import differential

            spec = override(
                KINDED,
                **{
                    'parameters': {
                        'open': {
                            'dims': ['f'],
                            'dtype': 'bool',
                            'missing': {'by': 'f[kind]', 'fill': {'spare': False}, 'otherwise': True},
                        }
                    },
                    'variables.x.where': 'open',
                    'constraints.c.expression': 'x <= 7',
                },
            )
            sources = kinded_sources({'a': 'main', 'b': 'spare'})
            sources['open'] = pl.DataFrame({'f': ['a'], 'value': [True]})
            del sources['cap']
            with differential(spec, sources) as run:
                assert run.result.objective == pytest.approx(7.0, rel=1e-9, abs=1e-9), 'x[a] alone, at 7'
                assert run.relational.metrics().columns == 1, 'x is built at a and not at b'

    class TestAMissingRowReadByALabelAfterAnUpdate:
        @pytest.mark.parametrize(
            ('spec', 'given', 'change'),
            [
                pytest.param(
                    BY_KIND,
                    by_kind_sources(),
                    {'f.kind': pl.DataFrame({'f': ['a', 'b', 'c'], 'kind': ['main', 'spare', 'spare']})},
                    id='the-mapping-it-reads-the-label-from',
                ),
                pytest.param(
                    BY_KIND_GIVEN,
                    by_kind_sources(
                        **{'f.kind': pl.DataFrame({'f': ['a', 'b', 'c'], 'kind': ['main', 'spare', 'main']})},
                        on=pl.DataFrame({'f': ['a', 'b', 'c'], 'value': [True, True, True]}),
                    ),
                    {'on': pl.DataFrame({'f': ['a', 'b', 'c'], 'value': [True, False, True]})},
                    id='another-parameter-while-it-is-kept',
                ),
            ],
        )
        def test_an_update_answers_what_a_fresh_build_answers(
            self, spec: dict, given: dict[str, object], change: dict[str, object]
        ) -> None:
            """A missing row follows the mapping it reads a label from, and a bare name the rows the data gave, as at a build."""
            with sps.solve(spec, {**given, **change}) as reference, sps.build(spec, given) as model:
                model.solve()
                updated = model.update(change).solve()
                assert updated.objective == pytest.approx(reference.objective), 'the update reached a different optimum'


class TestRefusals:
    class TestAMissingRowReadByALabel:
        @pytest.mark.parametrize(
            ('patch', 'kinds', 'says'),
            [
                pytest.param(
                    {},
                    {'a': 'main', 'b': 'main'},
                    ["parameter 'cap' has no row at f=b", "its kind is 'main'", 'Give fill'],
                    id='a-label-fill-does-not-name',
                ),
                pytest.param(
                    {'mappings.f.kind': {'dim': 'kind', 'missing': 'absent'}},
                    {'a': 'main'},
                    ["parameter 'cap' has no row at f=b", 'f gives no kind there'],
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
                **{
                    'parameters.cap.missing': {'by': 'f[kind]', 'fill': {'spare': 0}, 'otherwise': 'refused'},
                    **patch,
                },
            )
            message = both_lanes_refuse(spec, kinded_sources(kinds), re.escape(says[0]))
            for words in says[1:]:
                assert words in message, f'the refusal does not say {words!r}: {message}'


class TestEdgeCases:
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
