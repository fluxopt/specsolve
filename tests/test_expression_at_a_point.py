"""Every expression read at one chosen point on both lanes with no solver, so every coordinate of a term is compared.

A solve sees a term only where its row binds (#1782); agreement is the claim here, not the value (#311).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from specsolve.errors import SpecsolveError
from tests.conftest import law_data, law_spec, relation
from tests.differential import at_a_point, by_coordinate
from tests.expression_space import rewrites, space, stride

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    import polars as pl

    from tests.expression_space import Node, Rewrite

    Read = Callable[[str | Mapping[str, Any]], pl.DataFrame]


def _spec() -> dict[str, Any]:
    """The law model with a season over ``t``, a relation that skips a snapshot, a lead per ``f`` and a scalar ``z``."""
    spec = law_spec('x <= 100', dims=['f', 't'])
    spec['dimensions']['s'] = {'dtype': 'str'}
    spec['parameters']['lead'] = {'dims': ['f'], 'dtype': 'int'}
    spec['relations'] = {
        'season_of': {'key': 't', 'values': 's'},
        'tariff_of': {'key': 't', 'values': 's', 'missing': 'absent'},
    }
    spec['variables']['z'] = {'dims': [], 'bounds': {'lower': 0, 'upper': 1}}
    return spec


def _data() -> dict[str, Any]:
    """``law_data`` over three snapshots, two in one season and the last in no tariff: a group, an edge and a gap."""
    from tests.oracle import pd

    snapshots = [0, 1, 2]
    return law_data() | {
        't': snapshots,
        's': ['warm', 'cold'],
        'season_of': relation('t', 's', snapshots, ['warm', 'warm', 'cold']),
        'tariff_of': relation('t', 's', snapshots, ['warm', 'warm', None]),
        'lead': pd.Series({'a': 1, 'b': 2}),
    }


#: Every twentieth rewrite joins the depth-two space in the census below.
CENSUS_STEP = 20
#: Of the 73 cases that samples, how many answered when the floor was set: all
#: 47 expressions, and 13 of the 26 rewrites. The other 13 are #1137's refusal.
ANSWERS = 60


@pytest.fixture(scope='module')
def agreed() -> Iterator[Read]:
    """The fixture fixed at one point: ``agreed(expression)`` is the table both lanes read, or a failure naming both."""
    with at_a_point(_spec(), _data()) as read:
        yield read


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrise the generated tables at whatever ``--sweep-depth`` and ``--sweep-shard`` ask for."""
    shard = metafunc.config.getoption('--sweep-shard')
    if 'node' in metafunc.fixturenames:
        nodes = stride(space(metafunc.config.getoption('--sweep-depth')), shard)
        metafunc.parametrize('node', nodes, ids=str)
    if 'rewrite' in metafunc.fixturenames:
        metafunc.parametrize('rewrite', stride(rewrites(), shard), ids=lambda r: f'{r.rule}: {r.before}')


def _answer(agreed: Read, expression: str | Mapping[str, Any]) -> pl.DataFrame | None:
    """The agreed table, or None where the relational lane refuses a construct it cannot build.

    That refusal is #1137's: a ``sum`` or ``shift`` along a dimension a
    constant term of the expression does not carry. The linopy lane reads it,
    so it is a gap already known, not a disagreement.
    """
    try:
        return agreed(expression)
    except SpecsolveError as exc:
        if 'specsolve cannot build' not in str(exc):
            raise
        return None


#: One line per construct the generator does not build; a new case is a ``pytest.param`` whose ``id`` names it.
OPERATORS = [
    pytest.param('sum(x)', id='sum-over-every-dimension'),
    pytest.param('2 * z', id='a-variable-with-no-dimensions'),
    pytest.param('x + z', id='a-variable-with-no-dimensions-beside-one-with-two'),
    pytest.param('sum(x) - z', id='a-variable-with-no-dimensions-beside-a-full-sum'),
    pytest.param('sum(y)', id='sum-over-every-dimension-of-a-partly-absent-variable'),
    pytest.param('sum(x * y, over=t)', id='sum-of-a-product-of-two-variables'),
    pytest.param('x * w - y', id='subtract-a-partly-absent-variable'),
    pytest.param('x / w', id='divide-by-a-parameter'),
    pytest.param('w / x', id='divide-by-a-variable'),
    pytest.param('x / y', id='divide-by-a-partly-absent-variable'),
    pytest.param('x / (w * y)', id='divide-by-a-parameter-times-a-partly-absent-variable'),
    pytest.param('x / (x - x)', id='divide-by-zero'),
    pytest.param('sum(x / y, over=f)', id='sum-of-a-quotient-by-a-partly-absent-variable'),
    pytest.param('sum(x / y + x, over=f)', id='sum-of-a-quotient-by-a-partly-absent-variable-beside-a-present-term'),
    pytest.param('x ** 2', id='square-a-variable'),
    pytest.param('(x + y) ** 2', id='square-a-sum-with-a-partly-absent-term'),
    pytest.param('2 ** x', id='a-variable-exponent'),
    pytest.param('x ** w', id='a-parameter-exponent'),
    pytest.param("shift(x, along=t, offset=1, edge='wrap')", id='shift-wrap'),
    pytest.param('shift(x, along=t, offset=lead, edge=0)', id='shift-by-a-parameter-offset'),
    pytest.param('shift(y, along=t, offset=2)', id='shift-a-partly-absent-variable-past-most-of-the-axis'),
    pytest.param('sum(shift(x, along=t, offset=1) + x, over=t)', id='sum-a-vacated-edge-beside-a-present-term'),
    pytest.param('sum(shift(x, along=t, offset=1) + x, over=f)', id='sum-across-a-vacated-edge'),
    pytest.param('shift(x, along=t, offset=1, within=season_of[s])', id='shift-within-a-group'),
    pytest.param(
        'sum(shift(x, along=t, offset=1, within=tariff_of[s]) + x, over=t)',
        id='sum-a-shift-within-a-partial-group-beside-a-present-term',
    ),
    pytest.param('sum_back(x, along=t, window=2)', id='sum-back'),
    pytest.param("sum_back(y, along=t, window=2, edge='wrap')", id='sum-back-wrap-over-a-partly-absent-variable'),
    pytest.param('sum_back(x, along=t, window=lead)', id='sum-back-by-a-parameter-window'),
    pytest.param('sum_back(x, along=t, window=2, within=season_of[s])', id='sum-back-within-a-group'),
    pytest.param(
        'sum(sum_back(x, along=t, window=2, within=tariff_of[s]) + x, over=t)',
        id='sum-a-sum-back-within-a-partial-group-beside-a-present-term',
    ),
    pytest.param('sum(x, over=t, by=season_of[s])', id='sum-by-a-relation'),
    pytest.param('sum(y, over=t, by=season_of[s])', id='sum-a-partly-absent-variable-by-a-relation'),
    pytest.param('sum(y * w + w, over=f)', id='sum-a-parameter-over-fewer-dimensions-beside-a-partly-absent-term'),
    pytest.param(
        'sum(shift(x, along=t, offset=1) + w, over=f)', id='sum-a-parameter-over-fewer-dimensions-beside-a-vacated-edge'
    ),
    pytest.param(
        {
            'dims': ['f', 't'],
            'cases': {'first': {'when': 'position(t) == 0', 'expression': 'w'}},
            'otherwise': 'shift(x, along=t, offset=1)',
        },
        id='cases-by-position',
    ),
    pytest.param(
        {'dims': ['f', 't'], 'cases': {'gated': {'when': 'gate', 'expression': 'y'}}, 'otherwise': 'x'},
        id='cases-by-a-condition',
    ),
]


class TestEveryExpressionAtAPoint:
    def test_every_expression_reads_the_same_on_both_lanes(self, agreed: Read, node: Node) -> None:
        if _answer(agreed, str(node)) is None:
            pytest.skip('specsolve cannot build it (#1137)')

    def test_a_rewrite_that_must_not_change_the_meaning_does_not_change_the_value(
        self, agreed: Read, rewrite: Rewrite
    ) -> None:
        before, after = _answer(agreed, str(rewrite.before)), _answer(agreed, str(rewrite.after))
        if before is None or after is None:
            pytest.skip('specsolve cannot build it (#1137)')
        assert by_coordinate(before) == pytest.approx(by_coordinate(after)), (
            f'`{rewrite.before}` and `{rewrite.after}` are one value under {rewrite.rule}, and read '
            f'{by_coordinate(before)} and {by_coordinate(after)}'
        )

    @pytest.mark.parametrize('expression', OPERATORS)
    def test_every_operator_reads_the_same_on_both_lanes(
        self, agreed: Read, expression: str | Mapping[str, Any]
    ) -> None:
        assert _answer(agreed, expression) is not None, 'a construct in this table is one both lanes build'

    def test_enough_of_the_sweep_reaches_an_answer(self, agreed: Read) -> None:
        """A skip reads like a pass, so one depth-two slice holds a floor under what the skips of #1137 leave."""
        cases = [str(node) for node in space(2)]
        cases += [str(pair.before) for pair in rewrites()[::CENSUS_STEP]]
        answered = sum(_answer(agreed, case) is not None for case in cases)
        assert answered >= ANSWERS, (
            f'{answered} of {len(cases)} sampled cases reached an answer, below the {ANSWERS} measured '
            f'when this floor was set — a lane has lost ground, and a skip would have hidden it'
        )
