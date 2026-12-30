"""A build reads the numbers of an entry off places that stand, and an update reads the same places at the values it is given.

The answer of an update is a fresh build's, which ``tests/test_update.py`` holds.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve import _collect
from specsolve._engine import assembly, factored, terms
from specsolve._engine.factored import Factored
from specsolve._engine.queries import QueryBuilder
from specsolve._names import InternalColumn
from specsolve.errors import DataError
from tests.helpers import named_spec

if TYPE_CHECKING:
    from collections.abc import Callable

    from mathspec.spec import Spec

#: What the coefficients of a constraint are keyed by, and its constants.
CELL = (InternalColumn.ROW, InternalColumn.COL)
ROW = (InternalColumn.ROW,)

T = pl.DataFrame({'t': [0, 1, 2]})

#: `over_t` with one row over no dimension, which weighs each `x` by `a` and a scalar `y` by `s`.
WEIGHED = named_spec(
    'over_t',
    {
        'parameters': {'a': {'dims': ['t']}, 's': {'dims': []}},
        'variables': {'y': {'dims': [], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {'row': {'dims': [], 'expression': 'sum(a * x) + s * y >= 1'}},
    },
)


def _one_row(row: str, objective: str | None = None) -> Spec:
    """`over_t` with `a` and `b` over `t` and the constraint `row` over `t`, which reads *row*; its objective reads *objective* where given."""
    return named_spec(
        'over_t',
        {
            'parameters': {'a': {'dims': ['t']}, 'b': {'dims': ['t']}},
            'constraints': {'row': {'dims': ['t'], 'expression': row}},
        },
        {'objective': {'expression': objective}} if objective else {},
    )


def _given(a: tuple[float, ...] = (1.0, 2.0, 4.0), b: tuple[float, ...] = (2.0, 0.5, 8.0)) -> dict[str, pl.DataFrame]:
    """The three steps of `t`, with `a` and `b` over them."""
    return {'t': T, 'a': T.with_columns(value=pl.Series(a)), 'b': T.with_columns(value=pl.Series(b))}


def _by_key(table: pl.DataFrame) -> dict[tuple[int, ...], float]:
    """The last column of *table* by the columns before it."""
    return {row[:-1]: row[-1] for row in table.iter_rows()}


def _read(share: Factored) -> dict[tuple[int, ...], float]:
    """The numbers *share* gives by key, those of a tied key added up."""
    return _by_key(share.keys.with_columns(share.numbers()).group_by(share.keys.columns, maintain_order=True).sum())


def _formed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What each expression a query builder forms from here on is formed for, in the order asked."""
    formed, real = [], QueryBuilder.expression

    def spied(self, expression, context, **kwargs):
        formed.append(context)
        return real(self, expression, context, **kwargs)

    monkeypatch.setattr(QueryBuilder, 'expression', spied)
    return formed


class TestContract:
    class TestABuildReadsItsNumbersOffTheFactoredShares:
        @pytest.mark.parametrize(
            ('row', 'given', 'coefficients'),
            [
                pytest.param(
                    'a * b * x >= 1', {}, {(0, 0): 2.0, (1, 1): 1.0, (2, 2): 32.0}, id='a product of two parameters'
                ),
                pytest.param('x / a >= 1', {}, {(0, 0): 1.0, (1, 1): 0.5, (2, 2): 0.25}, id='a divisor'),
                pytest.param(
                    '3 * a * x / b >= 1',
                    {},
                    {(0, 0): 1.5, (1, 1): 12.0, (2, 2): 1.5},
                    id='a number the model wrote, times a parameter and over another',
                ),
                pytest.param(
                    'a * x - b * x >= 1',
                    {},
                    {(0, 0): -1.0, (1, 1): 1.5, (2, 2): -4.0},
                    id='two terms at one cell, added up',
                ),
                pytest.param(
                    'a * x - b * x >= 1',
                    {'b': (1.0, 0.5, 8.0)},
                    {(1, 1): 1.5, (2, 2): -4.0},
                    id='two terms at one cell that cancel, left out of the matrix',
                ),
                pytest.param(
                    'a * x >= 1',
                    {'a': (1.0, 0.0, 4.0)},
                    {(0, 0): 1.0, (2, 2): 4.0},
                    id='a zero, left out of the matrix',
                ),
                pytest.param(
                    'a ** 2 * x >= 1',
                    {},
                    {(0, 0): 1.0, (1, 1): 4.0, (2, 2): 16.0},
                    id='a power, a value a query derived',
                ),
                pytest.param(
                    'x * sum(a) >= 1', {}, {(0, 0): 7.0, (1, 1): 7.0, (2, 2): 7.0}, id='a sum totalled under a product'
                ),
            ],
        )
        def test_the_coefficients_of_a_row_are_what_the_model_wrote_times_and_over_the_values(
            self, row: str, given: dict, coefficients: dict
        ) -> None:
            """The matrix holds what the share of the row gives at the values of the build, tied cells added up and a zero left out."""
            with sps.build(_one_row(row), _given(**given)) as model:
                built = model._built
            share, placement = built.factored['constraint', 'row'][CELL], built.constraints['row']
            read = {cell: number for cell, number in _read(share).items() if number}
            assert read == pytest.approx(coefficients), 'the share gives the coefficients the formula has at the data'
            written = built.tables.matrix_chunk(placement.start, placement.start + placement.height)
            assert _by_key(written.select(*CELL, InternalColumn.COEFFICIENT)) == pytest.approx(read), (
                'and the matrix holds the numbers the share gives'
            )

        @pytest.mark.parametrize(
            ('row', 'constants'),
            [
                pytest.param('a * x >= 1', [1.0, 1.0, 1.0], id='a number the model wrote'),
                pytest.param('x >= b', [2.0, 0.5, 8.0], id='a parameter'),
                pytest.param('x >= a * b', [2.0, 1.0, 32.0], id='a product of two parameters'),
                pytest.param('x >= b / a + 3', [5.0, 3.25, 5.0], id='a quotient beside a number the model wrote'),
                pytest.param(
                    'x >= a + shift(b, along=t, offset=1, edge=3)',
                    [4.0, 4.0, 4.5],
                    id='a number a shift writes at its edge, after the values of another parameter',
                ),
            ],
        )
        def test_the_constants_of_a_row_are_read_the_same_way(self, row: str, constants: list[float]) -> None:
            """A row's constant is what its share gives for the row, added up and moved to the other side."""
            with sps.build(_one_row(row), _given()) as model:
                built = model._built
            read = _read(built.factored['constraint', 'row'][InternalColumn.ROW,])
            assert [-read[at,] for at in range(3)] == pytest.approx(constants), (
                'the share gives the constants the formula has at the data'
            )
            assert built.tables.rows.get_column(InternalColumn.CONSTANT).to_list() == pytest.approx(constants), (
                'and the rows hold them'
            )

        def test_the_costs_and_the_constant_of_an_objective_are_read_the_same_way(self) -> None:
            """The objective has a share of costs by column and one of constants with no key."""
            with sps.build(_one_row('x >= 1', 'sum(a * x) + sum(a * b) + 3'), _given()) as model:
                built = model._built
            shares = built.factored['objective', '']
            costs = _read(shares[InternalColumn.COL,])
            assert costs == pytest.approx({(0,): 1.0, (1,): 2.0, (2,): 4.0}), 'each cost is the value of a at its step'
            assert _by_key(built.tables.obj.select(InternalColumn.COL, InternalColumn.COEFFICIENT)) == pytest.approx(
                costs
            ), 'and the objective holds the costs the share gives'
            assert shares[()].numbers().sum() == pytest.approx(38.0), 'a times b at each step, and the three beside'
            assert built.tables.objective_constant == pytest.approx(38.0), 'and the objective holds that constant'

    class TestEveryUpdateOfAKindDoesTheSameWork:
        @pytest.mark.parametrize(
            'labels',
            [
                pytest.param(lambda step: [0, 1, 2], id='new-numbers'),
                pytest.param(lambda step: [step, step + 1, step + 2], id='a-window-that-moves'),
            ],
        )
        def test_the_first_one_runs_one_query_more_than_the_ones_after_it(self, monkeypatch, labels) -> None:
            """The build settled where each number is read, so the first update finds only which coefficients read `a`, which the next ones are told."""
            engine, queries = _collect._engine, []
            monkeypatch.setattr(_collect, '_engine', lambda: queries.append(1) or engine())

            def given(step: int) -> dict[str, pl.DataFrame]:
                t = pl.DataFrame({'t': labels(step)})
                return {'t': t, 'a': t.with_columns(value=pl.lit(1.0 + step)), 'b': t.with_columns(value=pl.lit(1.0))}

            ran = []
            with sps.build(_one_row('a * x >= b'), given(0)) as model:
                for step in (1, 2, 3):
                    queries.clear()
                    model.update(given(step))
                    ran.append(len(queries))
            assert ran[0] - ran[1] == 1, f'the first update ran {ran[0]} queries and the second {ran[1]}'
            assert ran[1] == ran[2], f'the second and third updates ran {ran[1:]} queries'

    class TestAnUpdateReadsAParameterOffItsOwnTable:
        @pytest.mark.parametrize(
            ('row', 'changed', 'again'),
            [
                pytest.param('a * x >= b', ['b'], False, id='a constant'),
                pytest.param('a * x >= b', ['a'], False, id='a coefficient'),
                pytest.param('x / a >= b', ['a'], False, id='a divisor'),
                pytest.param('a * b * x >= 1', ['a', 'b'], False, id='two parameters multiplied beside a variable'),
                pytest.param('x >= sum(a, over=t) - b', ['b'], True, id='a constant beside a sum every row reads'),
                pytest.param('a ** 2 * x >= b', ['b'], False, id='a constant beside a power that stands'),
                pytest.param('a ** 2 * x >= b', ['a'], True, id='a power'),
                pytest.param('x * sum(a) >= b', ['a'], True, id='a sum totalled under a product'),
                pytest.param(
                    'x >= shift(b, along=t, offset=1, edge=3)', ['b'], False, id='a constant with a number at its edge'
                ),
            ],
        )
        def test_the_terms_of_a_row_are_formed_again_only_for_what_no_table_of_a_parameter_holds(
            self, monkeypatch, row: str, changed: list[str], again: bool
        ) -> None:
            """The row is revalued either way: off the tables of its parameters, or off its terms where a query derived a value or its constants are read by no row."""
            with sps.build(_one_row(row), _given()) as model:
                formed, since = _formed(monkeypatch), model.timings().height
                model.update({name: T.with_columns(value=pl.Series([3.0, 5.0, 7.0])) for name in changed})
                laps = model.timings().slice(since).filter(phase='build', entry='row').get_column('step').to_list()
            assert laps == ['revalued'], 'the row is taken from the standing build with new numbers, and is not built'
            of_the_row = [context for context in formed if "'row'" in context]
            assert bool(of_the_row) == again, f'the update formed {of_the_row}'

        def test_a_row_built_at_no_coordinate_is_not_read(self, monkeypatch) -> None:
            """`never` reads the power of the parameter that changes and has no row, so it has no number to give."""
            spec = named_spec(
                'over_t',
                {
                    'parameters': {'a': {'dims': ['t']}, 'on': {'dims': ['t'], 'dtype': 'bool'}},
                    'constraints': {
                        'enough': {'dims': ['t'], 'expression': 'a ** 2 * x >= 1'},
                        'never': {'dims': ['t'], 'where': 'on', 'expression': 'a ** 2 * x >= 2'},
                    },
                },
            )
            a = T.with_columns(value=pl.lit(1.0))
            with sps.build(spec, {'t': T, 'a': a, 'on': T.with_columns(value=pl.lit(False))}) as model:
                formed = _formed(monkeypatch)
                model.update({'a': a.with_columns(value=pl.lit(2.0))})
            assert [context for context in formed if "'enough'" in context], (
                'the row with a number has its terms formed'
            )
            assert not [context for context in formed if "'never'" in context], 'and the row with none is left alone'

    class TestAnUpdateReadsAgainOnlyWhatAChangedValueIsIn:
        def test_a_table_no_changed_parameter_is_in_is_not_written_again(self) -> None:
            """`b` is in the constants alone, so the matrix of the build before is the one of this build."""
            with sps.build(_one_row('a * x >= b'), _given()) as model:
                before = model._built.tables
                now = model.update({'b': T.with_columns(value=pl.lit(3.0))})._built.tables
            assert now.rows is not before.rows, 'the constants are new'
            assert now.matrix is before.matrix, 'no coefficient is written again'

        @pytest.mark.parametrize(
            ('first', 'was', 'now', 'read'),
            [
                pytest.param(1.0, 2.0, 3.0, [1], id='another number'),
                pytest.param(0.0, 2.0, 3.0, [1], id='another number beside a zero the matrix left out'),
                pytest.param(1.0, 2.0, 0.0, [1, None], id='a zero, which leaves the matrix'),
                pytest.param(1.0, 0.0, 3.0, [None], id='a number where a zero was, which builds the row'),
            ],
        )
        def test_one_coefficient_of_ten_is_read_alone_unless_it_enters_or_leaves_the_matrix(
            self, monkeypatch, tmp_path, first: float, was: float, now: float, read: list[int | None]
        ) -> None:
            """`s` is in the coefficient of `y` alone: the nine of `x` are read again only where a zero leaves, and a share built at a zero has no row for it."""
            steps = pl.DataFrame({'t': range(9)})
            sources = {'t': steps, 'a': steps.with_columns(value=pl.Series([first] + [1.0] * 8)), 's': was}
            with sps.build(WEIGHED, sources) as model, sps.build(WEIGHED, sources | {'s': now}) as fresh:
                calls, real = [], Factored.numbers
                monkeypatch.setattr(
                    Factored,
                    'numbers',
                    lambda self, at=None, changed=(): calls.append((self, at)) or real(self, at, changed),
                )
                model.update({'s': now})
                share = model._built.factored['constraint', 'row'][CELL]
                got, want = (m.write(tmp_path / 'model.lp').read_text() for m in (model, fresh))
            sizes = [None if at is None else len(at) for of, at in calls if of is share]
            assert sizes == read, f'the update read {sizes} of the numbers of the row, every one being None'
            assert got == want

    class TestTwoTermsOfOneVariable:
        @pytest.mark.parametrize(
            ('row', 'objective', 'key', 'keys'),
            [
                pytest.param('a * x + b * x >= 1', None, ('constraint', 'row'), CELL, id='in a constraint'),
                pytest.param(
                    'x >= 1',
                    'sum(a * x) + sum(b * x)',
                    ('objective', ''),
                    (InternalColumn.COL,),
                    id='in the objective, whose share a build leaves in no order',
                ),
            ],
        )
        def test_an_update_adds_them_up_as_a_build_does(self, tmp_path, row, objective, key, keys) -> None:
            """The two coefficients of an `x` are one number of the model, so the share is in key order and an update of `a` reads `b` beside it."""
            spec, changed = _one_row(row, objective), _given(a=(3.0, 5.0, 7.0))
            with sps.build(spec, _given()) as model, sps.build(spec, changed) as fresh:
                share = model._built.factored[key][keys]
                model.update({'a': changed['a']})
                steps = model.timings().filter(pl.col('run') == pl.col('run').max())['step'].to_list()
                got, want = (m.write(tmp_path / f'{i}.lp').read_text() for i, m in enumerate((model, fresh)))
            assert share.runs is not None and share.runs.tolist() == [0, 2, 4], (
                f'the runs of the two terms of each x start at {share.runs}'
            )
            assert 'revalued' in steps, f'the update ran {steps}, with no entry given new numbers'
            assert got == want

    class TestAStandingShareOutOfStepWithItsValuesIsBuilt:
        def test_the_row_is_built_as_a_fresh_build_builds_it(self, tmp_path) -> None:
            """No update reaches this, so a value of the standing share is put over fewer rows by hand: the row is then built, not read at places that are not its own."""
            spec = _one_row('sum(a) * x * b >= sum(a)')
            changed = _given(a=(3.0, 5.0, 7.0), b=(1.0, 3.0, 9.0))
            with sps.build(spec, _given()) as model, sps.build(spec, changed) as fresh:
                shares = model._built.factored['constraint', 'row']
                shares[CELL] = shares[CELL].with_each(lambda v: replace(v, table=v.table.head(2)) if v.parameter else v)
                before = model.timings().height
                model.update({'a': changed['a'], 'b': changed['b']})
                steps = model.timings().slice(before).filter(pl.col('entry') == 'row')['step'].to_list()
                got, want = (m.write(tmp_path / f'{i}.lp').read_text() for i, m in enumerate((model, fresh)))
            assert steps == ['constraints'], f'the update ran {steps} for the row, which is to be built'
            assert got == want

    class TestAnUpdateRefusesWhatABuildRefuses:
        @pytest.mark.parametrize(
            ('row', 'b'),
            [
                pytest.param('x >= b / a', (2.0, 0.5, 8.0), id='a constant divided by a value that is now zero'),
                pytest.param('x >= 0 * b / a', (2.0, 0.5, 8.0), id='a zero the model wrote, divided so'),
                pytest.param('(b / a) * x >= 1', (0.0, 0.5, 8.0), id='a coefficient left out as zero, divided so'),
                pytest.param('(b * x) / a >= 1', (0.0, 0.5, 8.0), id='a term left out as zero, divided so'),
                pytest.param('0 * x / a >= 1', (2.0, 0.5, 8.0), id='a term the model wrote a zero before, divided so'),
                pytest.param(
                    'x / (b / a) >= 1', (2.0, 0.5, 8.0), id='a variable over a quotient whose divisor is now zero'
                ),
                pytest.param(
                    'x >= shift(b, along=t, offset=1, edge=0) / a',
                    (2.0, 0.5, 8.0),
                    id='the zero a shift writes at its edge, divided so',
                ),
            ],
        )
        def test_a_number_a_zero_divisor_leaves_undefined(self, row, b) -> None:
            """A zero divisor leaves a number that is not finite as it does in a build, also where the build left the row out of its share as a zero (#2552)."""
            spec, zero = _one_row(row), _given(a=(0.0, 2.0, 4.0), b=b)
            with pytest.raises(DataError, match='not finite where the model divides by') as built:
                sps.build(spec, zero)
            with sps.build(spec, _given(b=b)) as model, pytest.raises(DataError) as updated:
                model.update({'a': zero['a']})
            assert str(updated.value) == str(built.value)

        @pytest.mark.parametrize(
            ('row', 'numbers'),
            [
                pytest.param('z >= sum(a, over=t, by=t[of]) / by', 4, id='beside a divisor, which is read'),
                pytest.param('z >= sum(a, over=t, by=t[of]) + by', 5, id='beside no divisor, where it has no row'),
            ],
        )
        def test_the_zero_of_an_empty_sum(self, row: str, numbers: int) -> None:
            """No step is in the last group, so its sum is a zero that reads no value: a divisor beside it is refused at zero as a build refuses it (#2552)."""
            spec = named_spec(
                'over_t',
                {
                    'dimensions': {'g': {'dtype': 'int'}},
                    'mappings': {'t': {'of': {'dim': 'g'}}},
                    'parameters': {'a': {'dims': ['t']}, 'by': {'dims': ['g']}},
                    'variables': {'z': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}}},
                    'constraints': {'row': {'dims': ['g'], 'expression': row}},
                },
            )
            groups = pl.DataFrame({'g': [0, 1]})

            def given(last: float) -> dict[str, pl.DataFrame]:
                return {
                    't': T,
                    't.of': T.with_columns(of=pl.Series([0, 0, 0])),
                    'g': groups,
                    'a': T.with_columns(value=pl.lit(1.0)),
                    'by': groups.with_columns(value=pl.Series([2.0, last])),
                }

            def outcome(build: Callable[[], object]) -> str:
                try:
                    build()
                except DataError as refusal:
                    return str(refusal)
                return 'built'

            with sps.build(spec, given(4.0)) as model:
                share = model._built.factored['constraint', 'row'][ROW]
                updated = outcome(lambda: model.update({'by': given(0.0)['by']}))
            assert share.keys.height == numbers, (
                'the three steps of the first group, then the zero beside a divisor, or the two values of `by` added'
            )
            assert updated == outcome(lambda: sps.build(spec, given(0.0)).close())
            assert ('not finite where the model divides by' in updated) == ('/' in row), updated

        def test_a_refusal_counts_what_a_build_counts(self) -> None:
            """A quotient every row reads is one number to a build and one to each row of an update, so the entry is built for its refusal (#2552)."""
            spec = named_spec(
                'over_t',
                {
                    'parameters': {'s': {'dims': []}},
                    'constraints': {'row': {'dims': ['t'], 'expression': 'x >= s / s'}},
                },
            )
            with pytest.raises(DataError) as built:
                sps.build(spec, {'t': T, 's': 0.0})
            with sps.build(spec, {'t': T, 's': 2.0}) as model, pytest.raises(DataError) as updated:
                model.update({'s': 0.0})
            assert str(updated.value) == str(built.value)

    class TestAnUpdateIsAFreshBuild:
        @pytest.mark.parametrize(
            ('row', 'objective'),
            [
                pytest.param('a * b * x >= b', 'sum(a * b * x)', id='two values in each coefficient and each cost'),
                pytest.param('a * x + b * x >= a * b', 'sum(x / a + b * x)', id='two terms of one variable'),
                pytest.param('x >= shift(b, along=t, offset=1, edge=3) * a', None, id='a number a shift writes'),
                pytest.param('x >= sum(a, over=t) - b', 'sum(x) + sum(a * b)', id='a sum every row reads'),
                pytest.param('x * sum(a, over=t) >= b ** 2', None, id='a sum under a variable beside a power'),
                pytest.param('x >= a / b + 2', 'sum(b * x) + sum(a / b)', id='a quotient among the constants'),
            ],
        )
        def test_after_each_of_a_run_of_updates(self, tmp_path, row, objective) -> None:
            """`a` alone twice, `b`, `a` again, then both: what stood of a number while `a` alone changed is read again once `b` has (#2552)."""
            spec, given = _one_row(row, objective), _given()
            changes = [
                {'a': (2.0, 4.0, 8.0)},
                {'a': (4.0, 8.0, 0.5)},
                {'b': (4.0, 2.0, 1.0)},
                {'a': (1.0, 0.5, 2.0)},
                {'a': (8.0, 2.0, 4.0), 'b': (0.5, 4.0, 2.0)},
            ]
            with sps.build(spec, given) as model:
                for step, change in enumerate(changes):
                    given = given | {name: T.with_columns(value=pl.Series(values)) for name, values in change.items()}
                    model.update({name: given[name] for name in change})
                    with sps.build(spec, given) as fresh:
                        got, want = (m.write(tmp_path / f'{i}.lp').read_text() for i, m in enumerate((model, fresh)))
                    assert got == want, f'update {step}, of {sorted(change)}'

    class TestAnUpdateOfTheSameValuesAgain:
        def test_it_reads_no_other_value(self, monkeypatch) -> None:
            """The second update of `a` alone multiplies what stood of each number by its value of `a`, so no value of `b` is read (#2552)."""
            with sps.build(_one_row('a * b * x >= a * b'), _given()) as model:
                model.update({'a': T.with_columns(value=pl.Series([2.0, 4.0, 8.0]))})
                read, real = [], factored._as_one
                monkeypatch.setattr(factored, '_as_one', lambda values: read.append(len(values)) or real(values))
                model.update({'a': T.with_columns(value=pl.Series([4.0, 8.0, 0.5]))})
            assert read == [1, 1], (
                f'the coefficients and the constants each read the values of `a` alone, and read {read}'
            )

        def test_what_stood_of_some_numbers_is_not_what_stood_of_others(self) -> None:
            """A share asked for other numbers than it kept reads what stood of those (#2552)."""
            with sps.build(_one_row('a * b * x >= 1'), _given()) as model:
                share = model._built.factored['constraint', 'row'][CELL]
            first = share.numbers(np.array([0]), [0]).to_list()
            others = share.numbers(np.array([1, 2]), [0]).to_list()
            assert (first, others) == ([2.0], [1.0, 32.0]), '`a * b` at the first step, then at the two after it'

        def test_a_share_keeps_what_stood_for_the_last_set_of_values_alone(self) -> None:
            """An update of `b` after ones of `a` leaves the share one kept read, of `b` (#2552)."""
            with sps.build(_one_row('a * b * x >= 1'), _given()) as model:
                for name in 'aab':
                    model.update({name: T.with_columns(value=pl.Series([3.0, 5.0, 7.0]))})
                share = model._built.factored['constraint', 'row'][CELL]
            kept = [[share.values[i].parameter for i in asked] for asked in share._stood]
            assert kept == [['b']], 'what stood while `a` changed went when `b` did'

    class TestAConstantOverFewerDimensionsThanItsRow:
        def test_its_values_are_held_beside_no_row(self) -> None:
            """`sum(a)` is one number every row reads: read by row, every value of `a` would stand beside every row (#2552)."""
            with sps.build(_one_row('x <= sum(a, over=t)'), _given()) as model:
                shares = model._built.factored.get(('constraint', 'row'), {})
            assert ROW not in shares, 'the constants of the row are read off its terms'

    class TestValuesNoChangedParameterIsIn:
        def test_they_are_not_collected_where_the_terms_of_a_row_are_formed_again(self, monkeypatch) -> None:
            """The row reads `b` under a power, so its terms are formed again; of what they read by row only `b` is collected, as `sum(a)` stands (#2552)."""
            with sps.build(_one_row('x * sum(a, over=t) >= b ** 2'), _given()) as model:
                collects, real = [], terms.collected
                monkeypatch.setattr(terms, 'collected', lambda query: collects.append(1) or real(query))
                model.update({'b': T.with_columns(value=pl.Series([3.0, 5.0, 7.0]))})
            assert len(collects) == 1, f'{len(collects)} tables of values were collected'

    class TestNumbersNearTheEdgeOfWhatAFloatHolds:
        @pytest.mark.parametrize('value', [1e-200, 1e200])
        def test_a_product_and_a_quotient_that_cancel(self, value: float) -> None:
            """`b * a / s` is *value* where all three are, and is neither zero nor infinite on the way there (#2552)."""
            spec = named_spec(
                'over_t',
                {
                    'parameters': {name: {'dims': ['t']} for name in 'abs'},
                    'constraints': {'row': {'dims': ['t'], 'expression': '(b * x) * (a / s) >= 1'}},
                },
            )
            with sps.build(spec, {'t': T} | {name: T.with_columns(value=pl.lit(value)) for name in 'abs'}) as model:
                coefficients = model._built.tables.matrix.get_column(InternalColumn.COEFFICIENT).to_list()
            assert coefficients == [value] * 3, 'each of the three coefficients is the one value'

        def test_a_divisor_changed_alone_beside_two_values_whose_product_no_float_holds_whole(self) -> None:
            """`a * b` alone is short of the smallest whole float, so what stands of each coefficient is not kept and the update reads all three values (#2552)."""
            spec = named_spec(
                'over_t',
                {
                    'parameters': {name: {'dims': ['t']} for name in 'abs'},
                    'constraints': {'row': {'dims': ['t'], 'expression': 'a * b * x / s >= 1'}},
                },
            )
            given = {'t': T, 'a': 1.2345e-160, 'b': 1.1111e-160, 's': 1e-300}
            given = {name: T.with_columns(value=pl.lit(v)) if name != 't' else v for name, v in given.items()}
            with sps.build(spec, given) as model:
                for divisor in (2e-300, 4e-300):
                    model.update({'s': T.with_columns(value=pl.lit(divisor))})
                coefficients = model._built.tables.matrix.get_column(InternalColumn.COEFFICIENT).to_list()
            assert coefficients == pytest.approx([1.2345e-160 / 4e-300 * 1.1111e-160] * 3, rel=1e-12, abs=0), (
                'each coefficient is the quotient times `b`, to the rounding of a float'
            )

    class TestAProductOfTwoTermsThatReadOneParameter:
        @pytest.mark.parametrize(
            'objective',
            [
                pytest.param('sum((a * x) * (a * x))', id='a weighted square'),
                pytest.param('sum((a * x - b) * (a * x - b))', id='a weighted distance squared'),
                pytest.param('sum((a * x) * (b * x))', id='two weights'),
            ],
        )
        def test_it_builds_and_an_update_is_a_fresh_build(self, tmp_path, objective) -> None:
            """Both terms hold the place of the same value of `a`, each in a column of its own (#2552)."""
            spec, changed = _one_row('x >= 1', objective), _given(a=(3.0, 5.0, 7.0))
            with sps.build(spec, _given()) as model, sps.build(spec, changed) as fresh:
                model.update({'a': changed['a']})
                got, want = (m.write(tmp_path / f'{i}.lp').read_text() for i, m in enumerate((model, fresh)))
            assert got == want

    class TestACostAfterColumnsMoved:
        def test_it_is_written_to_the_column_it_is_of(self, tmp_path) -> None:
            """`w` gains two columns, which puts the kept objective in column order, where the share of its costs is in the order of its terms (#2552)."""
            spec = named_spec(
                'over_t',
                {
                    'parameters': {
                        'cx': {'dims': ['t']},
                        'cy': {'dims': ['t']},
                        'on': {'dims': ['t'], 'dtype': 'bool'},
                    },
                    'variables': {
                        'w': {'dims': ['t'], 'where': 'on', 'bounds': {'lower': 0, 'upper': 10}},
                        'y': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 10}},
                    },
                    'constraints': {'some': {'dims': [], 'expression': 'sum(w) >= 1'}},
                    'objective': {'expression': 'sum(cy * y) + sum(cx * x)'},
                },
            )
            first = {
                't': T,
                'cx': T.with_columns(value=pl.Series([1.0, 2.0, 3.0])),
                'cy': T.with_columns(value=pl.Series([10.0, 20.0, 30.0])),
                'on': T.with_columns(value=pl.Series([True, False, False])),
            }
            on, cy = T.with_columns(value=pl.lit(value=True)), T.with_columns(value=pl.Series([100.0, 200.0, 300.0]))
            with sps.build(spec, first) as model, sps.build(spec, first | {'on': on, 'cy': cy}) as fresh:
                model.update({'on': on})
                model.update({'cy': cy})
                got, want = (m.write(tmp_path / f'{i}.lp').read_text() for i, m in enumerate((model, fresh)))
            assert got == want


class TestEdgeCases:
    class TestValuesAtTheRowsAShareHoldsThemAt:
        @pytest.mark.parametrize(
            ('rows', 'values'),
            [
                pytest.param({'t': [0, 1, 2], 'value': [5.0, 6.0, 7.0]}, [5.0, 6.0, 7.0], id='the same rows'),
                pytest.param({'t': [2, 0, 1], 'value': [7.0, 5.0, 6.0]}, [5.0, 6.0, 7.0], id='rows in another order'),
                pytest.param(
                    {'t': [2, 0, 1], 'value': [7.0, None, 6.0]},
                    [None, 6.0, 7.0],
                    id='rows in another order, a value missing',
                ),
                pytest.param({'t': [0, 1, 3], 'value': [5.0, 6.0, 7.0]}, None, id='another label'),
                pytest.param({'t': [0, 1], 'value': [5.0, 6.0]}, None, id='a row fewer'),
                pytest.param({'t': [1, 0, 1], 'value': [5.0, 6.0, 7.0]}, None, id='a label twice for another'),
                pytest.param({'t': ['2', '0', '1'], 'value': [7.0, 5.0, 6.0]}, None, id='labels of another type'),
                pytest.param({'u': [0, 1, 2], 'value': [5.0, 6.0, 7.0]}, None, id='another dimension'),
            ],
        )
        def test_they_come_in_the_order_of_the_ones_a_share_has_or_not_at_all(
            self, rows: dict, values: list | None
        ) -> None:
            """New values are read at the places of a share only at the coordinates of the ones it has, whatever order they came in."""
            with sps.build(_one_row('a * x >= 1'), _given()) as model:
                [had] = model._built.factored['constraint', 'row'][CELL].values
            table = pl.DataFrame(rows).rename({'value': InternalColumn.CONSTANT_TERM})
            new = replace(had, table=table, dims=tuple(table.columns[:-1]))
            at = new.at_the_rows_of(had)
            assert (None if at is None else at.table.get_column(InternalColumn.CONSTANT_TERM).to_list()) == values, (
                'the values at the rows of the ones the share has, or none where they are over other coordinates'
            )

    class TestConstantsAShareGivesOtherThanTheBuildRead:
        def test_they_are_not_kept_and_an_update_reads_them_as_a_build_does(self, monkeypatch, tmp_path) -> None:
            """A share that gives twice the constants the build read is not kept, so the update forms the terms of the row."""
            real = assembly._constants_by_row
            monkeypatch.setattr(assembly, '_constants_by_row', lambda *args, **kwargs: 2 * real(*args, **kwargs))
            spec, new = _one_row('a * x >= b'), _given(b=(3.0, 5.0, 7.0))
            with sps.build(spec, _given()) as model, sps.build(spec, new) as fresh:
                kept = model._built.factored['constraint', 'row']
                formed = _formed(monkeypatch)
                got, want = (m.write(tmp_path / 'model.lp').read_text() for m in (model.update({'b': new['b']}), fresh))
            assert CELL in kept, 'the coefficients are kept, so the probe is of the constants alone'
            assert (InternalColumn.ROW,) not in kept, 'constants read wrongly are not kept'
            assert [context for context in formed if "'row'" in context], 'so the update forms the terms of the row'
            assert got == want
