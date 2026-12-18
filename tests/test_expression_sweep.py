"""Every expression to a bounded depth means the same on both lanes, solved and read at a point (#311, #1782).

Depth three is 2,576 expressions against depth two's thirty (#1203), so ``--sweep-depth 3`` is its own, sharded job.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from mathspec import override

from specsolve.errors import SpecsolveError
from tests.differential import RTOL, NoFiniteAnswerError, at_a_point, by_coordinate, differential
from tests.expression_space import rewrites, space, stride
from tests.helpers import relation
from tests.linopy_lane.loader import OracleCannotBuildError
from tests.models import law_data, law_spec

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    import polars as pl

    from tests.expression_space import Node, Rewrite

    Read = Callable[[str | Mapping[str, Any]], pl.DataFrame]

#: Every twentieth rewrite joins the depth-two space in the census — a fixed stride, so the sample is fixed too.
CENSUS_STEP = 20


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrise both sweeps at whatever ``--sweep-depth`` and ``--sweep-shard`` ask for."""
    shard = metafunc.config.getoption('--sweep-shard')
    if 'node' in metafunc.fixturenames:
        metafunc.parametrize('node', stride(space(metafunc.config.getoption('--sweep-depth')), shard), ids=str)
    if 'rewrite' in metafunc.fixturenames:
        metafunc.parametrize('rewrite', stride(rewrites(), shard), ids=lambda r: f'{r.rule}: {r.before}')


@pytest.fixture(scope='module')
def agreed() -> Iterator[Read]:
    """The law model with a season, a relation that skips a snapshot, a lead and a scalar `z`, fixed at one point."""
    from tests.oracle import pd

    spec = override(
        law_spec('x <= 100', dims=['f', 't']),
        [
            {
                'dimensions': {'s': {'dtype': 'str'}},
                'parameters': {'lead': {'dims': ['f'], 'dtype': 'int'}},
                'relations': {
                    'season_of': {'key': 't', 'values': 's'},
                    'tariff_of': {'key': 't', 'values': 's', 'missing': 'absent'},
                },
                'variables': {'z': {'dims': [], 'bounds': {'lower': 0, 'upper': 1}}},
            }
        ],
    )
    snapshots = [0, 1, 2]
    data = law_data() | {
        't': snapshots,
        's': ['warm', 'cold'],
        'season_of': relation('t', 's', snapshots, ['warm', 'warm', 'cold']),
        'tariff_of': relation('t', 's', snapshots, ['warm', 'warm', None]),
        'lead': pd.Series({'a': 1, 'b': 2}),
    }
    with at_a_point(spec, data) as read:
        yield read


def _solved(node: Node) -> tuple[float | None, str]:
    """The objective both lanes reach with *node* as the law model's one binding row, or why there is none."""
    try:
        with differential(law_spec(f'{node} <= 10', dims=sorted(node.dims)), law_data()) as run:
            return float(run.result.objective), ''
    except OracleCannotBuildError as exc:
        return None, f'the linopy lane cannot build it: {str(exc).splitlines()[0]}'
    except SpecsolveError as exc:
        if 'specsolve cannot build' not in str(exc):
            raise
        return None, f'specsolve cannot build it: {str(exc).splitlines()[0]}'
    except NoFiniteAnswerError:
        return None, 'this fixture admits no finite answer'


def _read(agreed: Read, expression: str | Mapping[str, Any]) -> pl.DataFrame | None:
    """The agreed table, or None where the relational lane refuses a construct it cannot build (#1137)."""
    try:
        return agreed(expression)
    except SpecsolveError as exc:
        if 'specsolve cannot build' not in str(exc):
            raise
        return None


class TestEdgeCases:
    class TestEveryExpressionToABoundedDepth:
        def test_every_expression_means_the_same_on_both_lanes(self, agreed: Read, node: Node) -> None:
            """Read at a point at any degree, and solved as a row where it is linear, which is all a row takes (#942)."""
            _, reason = _solved(node) if node.degree == 1 else (None, '')
            if _read(agreed, str(node)) is None:
                reason = reason or 'specsolve cannot build it (#1137)'
            if reason:
                pytest.skip(reason)

        def test_a_rewrite_that_must_not_change_the_meaning_moves_neither_answer_nor_value(
            self, agreed: Read, rewrite: Rewrite
        ) -> None:
            (before, why_not), (after, why_not_after) = _solved(rewrite.before), _solved(rewrite.after)
            skipped = [reason for reason in (why_not, why_not_after) if reason]
            if not skipped:
                assert before == pytest.approx(after, rel=RTOL), (
                    f'`{rewrite.before}` and `{rewrite.after}` are one model under {rewrite.rule}, '
                    f'and reached {before} and {after}'
                )
            read_before, read_after = _read(agreed, str(rewrite.before)), _read(agreed, str(rewrite.after))
            if read_before is None or read_after is None:
                skipped.append('specsolve cannot build it (#1137)')
            else:
                assert by_coordinate(read_before) == pytest.approx(by_coordinate(read_after)), (
                    f'`{rewrite.before}` and `{rewrite.after}` are one value under {rewrite.rule}, and read '
                    f'{by_coordinate(read_before)} and {by_coordinate(read_after)}'
                )
            if skipped:
                pytest.skip(skipped[0])

        @pytest.mark.parametrize(
            'expression',
            [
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
                pytest.param(
                    'sum(x / y + x, over=f)', id='sum-of-a-quotient-by-a-partly-absent-variable-beside-a-term'
                ),
                pytest.param('x ** 2', id='square-a-variable'),
                pytest.param('(x + y) ** 2', id='square-a-sum-with-a-partly-absent-term'),
                pytest.param('2 ** x', id='a-variable-exponent'),
                pytest.param('x ** w', id='a-parameter-exponent'),
                pytest.param("shift(x, along=t, offset=1, edge='wrap')", id='shift-wrap'),
                pytest.param('shift(x, along=t, offset=lead, edge=0)', id='shift-by-a-parameter-offset'),
                pytest.param('shift(y, along=t, offset=2)', id='shift-a-partly-absent-variable-past-most-of-the-axis'),
                pytest.param(
                    'sum(shift(x, along=t, offset=1) + x, over=t)', id='sum-a-vacated-edge-beside-a-present-term'
                ),
                pytest.param('sum(shift(x, along=t, offset=1) + x, over=f)', id='sum-across-a-vacated-edge'),
                pytest.param('shift(x, along=t, offset=1, within=season_of[s])', id='shift-within-a-group'),
                pytest.param(
                    'sum(shift(x, along=t, offset=1, within=tariff_of[s]) + x, over=t)',
                    id='sum-a-shift-within-a-partial-group-beside-a-present-term',
                ),
                pytest.param('sum_back(x, along=t, window=2)', id='sum-back'),
                pytest.param(
                    "sum_back(y, along=t, window=2, edge='wrap')", id='sum-back-wrap-over-a-partly-absent-variable'
                ),
                pytest.param('sum_back(x, along=t, window=lead)', id='sum-back-by-a-parameter-window'),
                pytest.param('sum_back(x, along=t, window=2, within=season_of[s])', id='sum-back-within-a-group'),
                pytest.param(
                    'sum(sum_back(x, along=t, window=2, within=tariff_of[s]) + x, over=t)',
                    id='sum-a-sum-back-within-a-partial-group-beside-a-present-term',
                ),
                pytest.param('sum(x, over=t, by=season_of[s])', id='sum-by-a-relation'),
                pytest.param('sum(y, over=t, by=season_of[s])', id='sum-a-partly-absent-variable-by-a-relation'),
                pytest.param(
                    'sum(y * w + w, over=f)', id='sum-a-parameter-over-fewer-dimensions-beside-an-absent-term'
                ),
                pytest.param(
                    'sum(shift(x, along=t, offset=1) + w, over=f)',
                    id='sum-a-parameter-over-fewer-dimensions-beside-a-vacated-edge',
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
            ],
        )
        def test_every_operator_reads_the_same_on_both_lanes(
            self, agreed: Read, expression: str | Mapping[str, Any]
        ) -> None:
            """One row per construct the generator does not build."""
            assert _read(agreed, expression) is not None, 'a construct in this table is one both lanes build'

        def test_enough_of_the_sweep_reaches_an_answer(self, agreed: Read) -> None:
            """A depth-two slice holds floors under answers and a ceiling over refusals, as a skip reads like a pass (#1213, #1137)."""
            sampled = [pair.before for pair in rewrites()[::CENSUS_STEP]]
            solved = [_solved(node) for node in [*(n for n in space(2) if n.degree == 1), *sampled]]
            answered = sum(value is not None for value, _ in solved)
            refused = sum('cannot build' in reason for _, reason in solved)
            read = sum(_read(agreed, str(node)) is not None for node in [*space(2), *sampled])

            assert answered >= 38, (
                f'{answered} of {len(solved)} sampled cases reached an answer: the fixture went degenerate'
            )
            assert refused <= 10, f'{refused} of {len(solved)} sampled cases were refused by a lane: a lane lost ground'
            assert read >= 60, f'{read} sampled cases read at a point: a lane lost ground'

    class TestTheShardsPartitionTheSweep:
        @pytest.mark.parametrize('spec', ['2/2', '-1/2', '0/0', '1', 'a/2', '0/2/2'], ids=str)
        def test_a_shard_the_division_does_not_contain_is_refused(self, spec: str) -> None:
            """A shard nobody runs is coverage lost in a green job, so the spec is checked rather than clamped."""
            with pytest.raises(pytest.UsageError):
                stride(space(1), spec)

        def test_every_case_is_in_exactly_one_shard(self) -> None:
            cases = space(2)
            for n in (2, 3, 4):
                seen = [case for i in range(n) for case in stride(cases, f'{i}/{n}')]
                assert sorted(map(str, seen)) == sorted(map(str, cases)), (
                    f'{n} shards do not partition the depth-two space'
                )
