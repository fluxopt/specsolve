"""What a solved result reads for a declared name or an expression the file never named."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import by_coordinate, in_coordinate_order, override, spec_mapping

#: Two generators of different cost meeting a load at each of three snapshots, and expressions over them.
PRICED = spec_mapping("""
dimensions:
  snapshot: {dtype: int, ordered: true}
  generator: {dtype: str}
parameters:
  p_max: {dims: [generator]}
  cost: {dims: [generator]}
  load: {dims: [snapshot]}
variables:
  p: {dims: [snapshot, generator], bounds: {lower: 0, upper: p_max}}
expressions:
  total_gen: sum(p, over=generator)
  spend: sum(p * cost, over=generator)
  answer: 21 * 2
  total_cost: sum(sum(p * cost, over=generator), over=snapshot)
  squared: sum(p * p, over=generator)
  price: dual(balance)
  weighted: dual(balance) * total_gen
  rational: 1 / (1 + total_gen)
constraints:
  balance: {dims: [snapshot], expression: total_gen == load}
objective: {sense: minimize, expression: 'sum(sum(p * cost, over=generator), over=snapshot)'}
""")

#: A size that is a given number where `fixed` has a row and a chosen one where the label is sizable.
SIZED = spec_mapping("""
dimensions:
  g: {dtype: str}
parameters:
  fixed: {dims: [g], missing: absent}
  sizable: {dims: [g], dtype: bool, missing: false}
  out: {dims: [g]}
variables:
  chosen: {dims: [g], where: sizable, bounds: {lower: 0, upper: 10}}
expressions:
  size: {dims: [g], cases: {given: {when: fixed, expression: fixed}}, otherwise: chosen}
constraints:
  enough: {dims: [g], where: sizable, expression: chosen >= out}
objective: {sense: minimize, expression: 'sum(chosen, over=g)'}
""")

#: The cheaper g1 serves the load up to its 100, and g2 the 20 over it.
PRIMAL = {
    ('g1', '0'): 50.0,
    ('g1', '1'): 100.0,
    ('g1', '2'): 80.0,
    ('g2', '0'): 0.0,
    ('g2', '1'): 20.0,
    ('g2', '2'): 0.0,
}

#: The balance's dual at each snapshot: g1's cost of 10, or g2's 20 where g1 is at its bound.
DUAL = [10.0, 20.0, 10.0]


def priced_sources(**replaced: object) -> dict[str, object]:
    """Two generators of cost 10 and 20, capped at 100, against a load of 50, 120 and 80."""
    return {
        'snapshot': [0, 1, 2],
        'generator': ['g1', 'g2'],
        'p_max': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [100.0, 100.0]}),
        'cost': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [10.0, 20.0]}),
        'load': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [50.0, 120.0, 80.0]}),
    } | replaced


def sized_sources(fixed: dict[str, float], out: tuple[float, float, float] = (2.0, 5.0, 1.0)) -> dict[str, object]:
    """Labels a, b and c, b alone sizable, a size *fixed* by label, and *out* at a, b and c."""
    return {
        'g': pl.DataFrame({'g': ['a', 'b', 'c']}),
        'fixed': pl.DataFrame({'g': list(fixed), 'value': list(fixed.values())}),
        'sizable': pl.DataFrame({'g': ['b'], 'value': [True]}),
        'out': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': list(out)}),
    }


class TestContract:
    class TestWhatAnExpressionReads:
        def test_an_expression_nothing_references_reads_the_value_the_primal_implies(self) -> None:
            """An expression no constraint references still reads sum(p * cost) at the primal the solve left."""
            with sps.solve(PRICED, priced_sources()) as result:
                assert by_coordinate(result.primal('p')) == PRIMAL
                assert in_coordinate_order(result.evaluate('spend')) == [500.0, 1400.0, 800.0], (
                    'each snapshot priced at the primal'
                )

        def test_a_scalar_expression_is_one_row_matching_the_objective(self) -> None:
            """An expression with no dimensions is a single value, and this one restates the objective."""
            with sps.solve(PRICED, priced_sources()) as result:
                assert result.objective == 2700.0
                assert by_coordinate(result.evaluate('total_cost')) == {(): 2700.0}, 'one row, the objective'

        @pytest.mark.parametrize(
            ('name', 'values'),
            [
                pytest.param('total_gen', [50.0, 120.0, 80.0], id='summed-over-one-of-two'),
                pytest.param('spend', [500.0, 1400.0, 800.0], id='a-product-summed-over-one-of-two'),
            ],
        )
        def test_the_table_carries_exactly_the_dims_the_expression_survives_over(self, name: str, values: list) -> None:
            """The table answers over the dimensions the expression still ranges over after its sums."""
            with sps.solve(PRICED, priced_sources()) as result:
                table = by_coordinate(result.evaluate(name))
            assert table == pytest.approx(
                {('0',): values[0], ('1',): values[1], ('2',): values[2]}, rel=1e-9, abs=1e-9
            ), 'a row per snapshot'

        def test_an_entry_reads_a_constraints_dual(self) -> None:
            """An entry that is dual(balance) is the constraint's own dual table, row for row."""
            with sps.solve(PRICED, priced_sources()) as result:
                assert in_coordinate_order(result.dual('balance')) == DUAL
                assert in_coordinate_order(result.evaluate('price')) == DUAL

        def test_a_divisor_that_adds_is_added_up_before_it_divides(self) -> None:
            """No degree rule holds an entry the math never reads, so 1 / (1 + total_gen) is one value per snapshot."""
            with sps.solve(PRICED, priced_sources()) as result:
                assert in_coordinate_order(result.evaluate('rational')) == pytest.approx(
                    [0.0196078431372549, 0.008264462809917356, 0.012345679012345678], rel=1e-9, abs=1e-9
                ), '1 / 51, 1 / 121 and 1 / 81'

    class TestWhereAnExpressionHasNoRow:
        def test_an_absent_coordinate_has_no_row(self) -> None:
            """Absence reaches a reader as it does a constraint, so the absent generator has no rows rather than zeros."""
            spec = override(
                PRICED,
                **{
                    'variables.p.where': 'p_max > 0',
                    'expressions': {'scaled': 'p * cost'},
                    'constraints.balance.expression': 'sum(p, over=generator) == load',
                },
            )
            sources = priced_sources(p_max=pl.DataFrame({'generator': ['g1', 'g2'], 'value': [200.0, 0.0]}))
            with sps.solve(spec, sources) as result:
                assert by_coordinate(result.evaluate('scaled')) == pytest.approx(
                    {('g1', '0'): 500.0, ('g1', '1'): 1200.0, ('g1', '2'): 800.0}, rel=1e-9, abs=1e-9
                ), 'g1 alone, and no row at g2'

        @pytest.mark.parametrize(
            'summed',
            [
                pytest.param('sum(p * r + bonus, over=generator)', id='a-product'),
                pytest.param('sum(p ** r + bonus, over=generator)', id='a-power'),
            ],
        )
        def test_a_product_is_absent_where_either_factor_is(self, summed: str) -> None:
            """r is 1 at g1 and absent at g2; presence leaves a product from both sides, so bonus is owed at g1 alone."""
            spec = override(
                PRICED,
                **{
                    'parameters.r_max': {'dims': ['generator']},
                    'parameters.bonus': {'dims': ['snapshot', 'generator']},
                    'variables.r': {
                        'dims': ['snapshot', 'generator'],
                        'bounds': {'lower': 1, 'upper': 1},
                        'where': 'r_max > 0',
                    },
                    'expressions.summed_with': summed,
                },
            )
            sources = priced_sources(
                r_max=pl.DataFrame({'generator': ['g1', 'g2'], 'value': [1.0, 0.0]}),
                bonus=pl.DataFrame(
                    {'snapshot': [0, 0, 1, 1, 2, 2], 'generator': ['g1', 'g2'] * 3, 'value': [10.0] * 6}
                ),
            )
            with sps.solve(spec, sources) as result:
                assert by_coordinate(result.primal('p')) == PRIMAL
                assert in_coordinate_order(result.evaluate('summed_with')) == [60.0, 110.0, 90.0], (
                    "g1's output and its one bonus of 10"
                )

        def test_a_dual_is_absent_where_its_constraint_has_no_row(self) -> None:
            """`balance` has no row at the first snapshot, so a sum that reads its dual has no value there, where the load alone would read 50."""
            spec = override(PRICED, **{'constraints.balance.where': 'load > 60'})
            with sps.solve(spec, priced_sources()) as result:
                assert by_coordinate(result.evaluate('dual(balance) + load')) == {('1',): 140.0, ('2',): 90.0}, (
                    'no row at snapshot 0'
                )

        @pytest.mark.parametrize(
            ('expression', 'fixed', 'out', 'expected'),
            [
                pytest.param('out / chosen', {'a': 4.0}, (2.0, 5.0, 1.0), {('b',): 1.0}, id='absent-variable'),
                pytest.param(
                    '1 + out / size',
                    {'a': 4.0},
                    (2.0, 5.0, 1.0),
                    {('a',): 1.5, ('b',): 2.0},
                    id='absent-beside-a-constant',
                ),
                pytest.param(
                    'out / size',
                    {'a': 4.0, 'c': 0.0},
                    (2.0, 5.0, 1.0),
                    {('a',): 0.5, ('b',): 1.0},
                    id='zero-in-the-data',
                ),
                pytest.param(
                    '1 + out / size',
                    {'a': 4.0, 'c': 0.0},
                    (2.0, 5.0, 1.0),
                    {('a',): 1.5, ('b',): 2.0},
                    id='zero-beside-a-constant',
                ),
                pytest.param(
                    'out / size',
                    {'a': 4.0, 'c': 2.0},
                    (2.0, 0.0, 1.0),
                    {('a',): 0.5, ('c',): 0.5},
                    id='zero-from-the-solve',
                ),
            ],
        )
        def test_a_quotient_is_absent_where_its_divisor_is_absent_or_zero(
            self, expression: str, fixed: dict, out: tuple, expected: dict
        ) -> None:
            """A reported quotient has no row where its divisor is absent or zero, however it got there, and no inf (#1775)."""
            spec = override(SIZED, **{'expressions.q': expression})
            with sps.solve(spec, sized_sources(fixed, out)) as result:
                assert by_coordinate(result.evaluate('q')) == pytest.approx(expected, rel=1e-9, abs=1e-9), (
                    'a row only where the divisor is nonzero'
                )

        @pytest.mark.parametrize(
            'fixed', [pytest.param({'a': 4.0}, id='absent'), pytest.param({'a': 4.0, 'c': 0.0}, id='zero')]
        )
        def test_a_sum_of_quotients_skips_the_one_whose_divisor_is_absent_or_zero(self, fixed: dict) -> None:
            """A term of a sum with no value is one term fewer, so the sum reads 2/4 + 5/5 and skips c (#1775)."""
            spec = override(SIZED, **{'expressions.q': 'sum(out / size, over=g)'})
            with sps.solve(spec, sized_sources(fixed)) as result:
                assert by_coordinate(result.evaluate('q')) == pytest.approx({(): 1.5}, rel=1e-9, abs=1e-9), (
                    'one row, the two terms that have a value'
                )

    class TestADivisorAMissingRowMakesZero:
        @pytest.mark.parametrize(
            'expression',
            [
                pytest.param('out / fixed', id='the-parameter'),
                pytest.param('out / (fixed * chosen)', id='beside-a-variable'),
                pytest.param('out / (fixed + spare)', id='a-sum-of-two'),
            ],
        )
        def test_a_reported_divisor_that_a_missing_row_makes_zero_is_refused_at_load(self, expression: str) -> None:
            """A missing row of a parameter whose missing value is 0 makes the divisor 0, so the entry is refused at load."""
            spec = override(
                SIZED,
                **{
                    'expressions.q': expression,
                    'parameters.fixed.missing': 0,
                    'parameters.spare': {'dims': ['g'], 'missing': 0},
                },
            )
            sources = sized_sources({'a': 4.0}) | {'spare': pl.DataFrame({'g': ['a'], 'value': [1.0]})}
            with pytest.raises(
                sps.errors.SchemaError,
                match="Named expression 'q': the divisor contains 'fixed', which is declared missing: 0",
            ):
                sps.solve(spec, sources)


class TestEdgeCases:
    class TestWhatAnExpressionReads:
        def test_a_variable_free_expression_is_legal_and_reads_its_constant(self) -> None:
            """The grammar admits a named expression with no variable, and its value is the constant it spells."""
            with sps.solve(PRICED, priced_sources()) as result:
                assert by_coordinate(result.evaluate('answer')) == pytest.approx({(): 42.0}, rel=1e-9, abs=1e-9), (
                    'one row, 21 * 2'
                )

        def test_a_dual_multiplies_like_any_number(self) -> None:
            """The balance pins total_gen to load, so dual(balance) * total_gen is the dual times the load."""
            with sps.solve(PRICED, priced_sources()) as result:
                assert in_coordinate_order(result.dual('balance')) == DUAL
                assert in_coordinate_order(result.evaluate('weighted')) == [500.0, 2400.0, 800.0], (
                    'the dual times the load at each snapshot'
                )

        @pytest.mark.parametrize(
            ('expression', 'values'),
            [
                pytest.param('sum(p, over=generator) ** 2', [2500.0, 14400.0, 6400.0], id='a-base'),
                pytest.param('1 / sum(p, over=generator)', [0.02, 0.008333333333333333, 0.0125], id='a-divisor'),
            ],
        )
        def test_an_operand_that_is_a_sum_is_read_whole(self, expression: str, values: list) -> None:
            """The power and the quotient are taken of the sum as its total, not of each generator's output and added (#1777)."""
            with sps.solve(PRICED, priced_sources()) as result:
                table = by_coordinate(result.evaluate(expression))
            assert table == pytest.approx(
                {('0',): values[0], ('1',): values[1], ('2',): values[2]}, rel=1e-9, abs=1e-9
            ), 'of the load at each'

        def test_an_expression_may_read_a_dual_the_file_never_priced(self) -> None:
            """The math reads nothing evaluated, so a dual stands in an expression as it stands in a declared entry."""
            with sps.solve(PRICED, priced_sources()) as result:
                assert in_coordinate_order(result.dual('balance')) == DUAL
                assert in_coordinate_order(result.evaluate('dual(balance) * 2')) == [20.0, 40.0, 20.0], (
                    'twice the dual at each snapshot'
                )

        def test_the_splice_steps_over_an_entry_of_its_own_name(self) -> None:
            """The spliced entry lands beside a declared one of its own name, so an expression still reads the declared one."""
            spec = override(PRICED, **{'expressions._evaluated': 'sum(p, over=generator) * 3'})
            with sps.solve(spec, priced_sources()) as result:
                assert in_coordinate_order(result.evaluate('_evaluated * 2')) == pytest.approx(
                    [300.0, 720.0, 480.0], rel=1e-9, abs=1e-9
                ), 'six times the load, as the declared `_evaluated` reads'

    class TestWhereAnExpressionHasNoRow:
        def test_a_variable_declared_zero_is_zero_under_a_nonlinear_read(self) -> None:
            """A variable whose missing value is 0 is zero where it has no row, so the absent generator adds 0.5 ** 0."""
            spec = override(
                PRICED,
                **{
                    'variables.p.where': 'p_max > 0',
                    'variables.p.missing': 0,
                    'expressions.grown': 'sum(0.5 ** p, over=generator)',
                },
            )
            sources = priced_sources(p_max=pl.DataFrame({'generator': ['g1', 'g2'], 'value': [200.0, 0.0]}))
            with sps.solve(spec, sources) as result:
                assert by_coordinate(result.primal('p')) == pytest.approx(
                    {('g1', '0'): 50.0, ('g1', '1'): 120.0, ('g1', '2'): 80.0}, rel=1e-9, abs=1e-9
                ), 'g1 alone serves the load'
                assert in_coordinate_order(result.evaluate('grown')) == pytest.approx(
                    [1.0, 1.0, 1.0], rel=1e-9, abs=1e-9
                ), 'about nothing at g1, and 1 at the absent g2'

        def test_a_quotient_is_absent_where_its_divisor_is_absent_or_zero(self) -> None:
            """A reported quotient has no row where its divisor is absent or zero, however it got there, and no inf (#1775)."""
            spec = override(SIZED, **{'expressions.q': 'out / size'})
            with sps.solve(spec, sized_sources({'a': 4.0})) as result:
                assert by_coordinate(result.evaluate('q')) == pytest.approx(
                    {('a',): 0.5, ('b',): 1.0}, rel=1e-9, abs=1e-9
                ), 'no row at c, whose size is absent through the cases'

        def test_a_zero_term_does_not_make_a_divisor_that_is_a_sum_zero(self) -> None:
            """The zero rule reads the total of a divisor that is a sum, 4 + 0, so every coordinate divides by 4."""
            spec = override(SIZED, **{'expressions.q': 'out / sum(fixed, over=g)'})
            with sps.solve(spec, sized_sources({'a': 4.0, 'c': 0.0})) as result:
                assert by_coordinate(result.evaluate('q')) == pytest.approx(
                    {('a',): 0.5, ('b',): 1.25, ('c',): 0.25}, rel=1e-9, abs=1e-9
                ), 'each out over 4'
