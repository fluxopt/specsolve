"""Two spellings ordinary algebra equates build one model, exactly where they carry the same absence.

What a zero, a missing row or an infinite value does under a divisor or a power is here too; a reduction distributing
over addition is in the expression sweep's rewrites.
"""

from __future__ import annotations

import re

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import RTOL, in_coordinate_order, override, schema_of, spec_mapping
from tests.models import law_data, law_spec

#: `x` total, `y` absent at f=b, `w` a dense coefficient.
DATA = law_data()


def _objective_of(expression: str) -> float:
    with sps.solve(law_spec(expression, dims=['t']), law_data()) as result:
        return float(result.objective)


def _spec(expression: str, objective: str = 'sum(x)') -> dict:
    """The shared model, with *expression* its one row over ``t``."""
    return law_spec(expression, dims=['t'], objective=objective)


def _objective_on_both_lanes(expression: str, objective: str = 'sum(x)') -> float:
    """Solve *expression* on both lanes and the LP file; return the agreed value."""
    from tests.differential import differential

    with differential(_spec(expression, objective), DATA, lp=True) as run:
        return float(run.result.objective)


#: Rewrites that must build the same model. ``reduction-is-linear`` holds only
#: while nothing is absent; ``commutative-add-under-absence`` holds because both
#: spellings carry the same absence.
LAWS = [
    pytest.param(
        'sum(x + w * x, over=f) <= 120',
        'sum(w * x + x, over=f) <= 120',
        id='commutative-add',
    ),
    pytest.param(
        'sum((x + w * x) + x, over=f) <= 120',
        'sum(x + (w * x + x), over=f) <= 120',
        id='associative-add',
    ),
    pytest.param(
        'sum(x - w * x, over=f) <= 120',
        'sum(x + (-1) * w * x, over=f) <= 120',
        id='subtraction-is-negated-addition',
    ),
    pytest.param(
        'sum(w * (x + x), over=f) <= 120',
        'sum(w * x + w * x, over=f) <= 120',
        id='distributive-over-a-variable-free-factor',
    ),
    pytest.param(
        'sum((x + x) / w, over=f) <= 120',
        'sum(x / w + x / w, over=f) <= 120',
        id='distributive-over-a-divisor',
    ),
    pytest.param(
        'sum(x + w * x, over=f) <= 120',
        'sum(x, over=f) + sum(w * x, over=f) <= 120',
        id='reduction-is-linear-when-every-operand-is-total',
    ),
    pytest.param(
        "sum(shift(shift(x, along=t, offset=1, edge='wrap'), along=t, offset=-1, edge='wrap'), over=f) <= 120",
        'sum(x, over=f) <= 120',
        id='cyclic-shift-is-invertible',
    ),
    pytest.param(
        'sum(y + w * y, over=f) <= 120',
        'sum(w * y + y, over=f) <= 120',
        id='commutative-add-under-absence',
    ),
]


#: Four ``f``, of which ``y`` exists at a, b and c and ``v`` at a and c, each beside a dense ``x``.
WIDE = spec_mapping("""
dimensions:
  f: {}
  t: {dtype: int, ordered: true}
parameters:
  gate: {dims: [f], dtype: bool, missing: false}
  gate2: {dims: [f], dtype: bool, missing: false}
  w: {dims: [f]}
variables:
  x: {dims: [f, t], bounds: {lower: 0, upper: 100}}
  y: {dims: [f, t], where: gate, bounds: {lower: 0, upper: 50}}
  v: {dims: [f, t], where: gate2, bounds: {lower: 0, upper: 50}}
objective: {sense: maximize, expression: sum(x)}
""")

#: ``WIDE`` with its ``f`` placed in two groups ``g``.
WIDE_GROUPED = override(WIDE, **{'dimensions.g': {}, 'relations': {'grp': {'key': 'f', 'values': 'g'}}})

#: Two dimensions and an objective, which each case fills with its own variables and row.
OVER_TWO = spec_mapping("""
dimensions:
  f: {}
  t: {dtype: int, ordered: true}
objective: {sense: maximize, expression: sum(x)}
""")

#: ``x`` capped by ten times ``d`` through the quotient ``x / d``.
DIVISOR = spec_mapping("""
dimensions:
  f: {dtype: str}
parameters:
  d: {dims: [f]}
variables:
  x: {dims: [f], bounds: {lower: 0, upper: 100}}
constraints:
  c: {dims: [f], expression: x / d <= 10}
objective: {sense: maximize, expression: sum(x)}
""")

#: ``d`` where it is 1 or more, and the literal 0 below.
WORTH_ZERO_BELOW_ONE = {'dims': ['f'], 'cases': {'small': {'when': 'd < 1', 'expression': '0'}}, 'otherwise': 'd'}

#: A weight per ``g``, which each case sums under a divisor of ``x``.
WHOLE_SUM = spec_mapping("""
dimensions:
  g: {dtype: str}
  t: {dtype: int, ordered: true}
parameters:
  w: {dims: [g]}
variables:
  x: {dims: [t], bounds: {lower: 0, upper: 100}}
objective: {sense: minimize, expression: 'sum(x, over=t)'}
""")

#: ``x`` under a coefficient that folds a quotient over a ``missing: 0`` parameter into a sum.
FOLDED_COEFFICIENT = spec_mapping("""
dimensions:
  i: {dtype: int, ordered: true}
parameters:
  a: {dims: [i]}
  b: {dims: [i]}
  e: {dims: [i], missing: 0}
variables:
  x: {dims: [i], bounds: {lower: 0, upper: 10}}
constraints:
  row: {dims: [i], expression: x * (a + b / (1 + e)) <= 10}
objective: {sense: maximize, expression: sum(x)}
""")


def _over_f(*values: float) -> pl.DataFrame:
    """A parameter over ``f`` holding *values* at a, then b."""
    return pl.DataFrame({'f': ['a', 'b'][: len(values)], 'value': list(values)})


def _divisor_sources(*d: float, **more: object) -> dict:
    """``a`` and ``b``, ``d`` holding *d* at them, and *more* beside."""
    return {'f': ['a', 'b'], 'd': _over_f(*d), **more}


def _wide_sources() -> dict:
    return {
        'gate': pl.DataFrame({'f': ['a', 'b', 'c'], 'value': [True, True, True]}),
        'gate2': pl.DataFrame({'f': ['a', 'c'], 'value': [True, True]}),
        'w': pl.DataFrame({'f': ['a', 'b', 'c', 'd'], 'value': [2.0, 3.0, 4.0, 5.0]}),
        'f': ['a', 'b', 'c', 'd'],
        't': [0, 1],
    }


class TestContract:
    class TestSpellingsAlgebraEquatesThatDeliberatelyDiffer:
        """Equal in ordinary algebra, and deliberately unequal here."""

        def test_absence_zero_does_not_disturb_a_reduction(self):
            """A reduction sums the y's that exist, so ``missing: 0`` changes nothing there."""
            from tests.differential import differential

            total = 'sum(y, over=f) <= 40'
            undefined = _objective_on_both_lanes(total, objective='sum(y)')

            spec = _spec(total, objective='sum(y)')
            spec['variables']['y']['missing'] = 0
            with differential(spec, DATA, lp=True) as run:
                zero = float(run.result.objective)

            assert zero == pytest.approx(undefined, rel=RTOL), (
                'a reduction sums what exists under either reading — missing: 0 adds zeros to it'
            )

        def test_shift_and_a_filled_shift_are_different_operators(self):
            """Bare, the vacated coordinate is absent and the row goes with it (#289); filled, the row survives."""
            bare = _objective_on_both_lanes('sum(x - shift(x, along=t, offset=1), over=f) <= 10')
            filled = _objective_on_both_lanes('sum(x - shift(x, along=t, offset=1, edge=0), over=f) <= 10')

            assert bare != pytest.approx(filled, rel=RTOL), (
                'a bare shift drops the first row; a filled one keeps it, so these cannot agree'
            )

        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('sum(x + y, over=f) <= 120', 400.0, id='together'),
                pytest.param('sum(x, over=f) + sum(y, over=f) <= 120', 240.0, id='apart'),
            ],
        )
        def test_a_reduction_does_not_distribute_over_addition_when_an_operand_is_absent(self, expression, objective):
            """x + y is absent at f=b, so summed together the reduction skips that coordinate and x[b] with it, which is free to its bound, while summed apart x[b] stays in the row and the cap binds the total (#311)."""
            from tests.differential import differential

            with differential(_spec(expression), DATA, lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'x[b] is free to its bound together, and the cap binds the total apart'
                )

        @pytest.mark.parametrize(
            ('also', 'objective', 'tolerance'),
            [
                pytest.param(None, -20.0, 1e-9, id='propagated'),
                pytest.param(
                    {'c_unsized': {'dims': ['f', 't'], 'where': 'NOT y', 'expression': 'x >= 60'}},
                    -140.0,
                    5e-10,
                    id='zero-filled',
                ),
            ],
        )
        def test_a_term_whose_variable_is_absent_is_not_a_term_worth_zero(self, also, objective, tolerance):
            """At f=a, y covers 50 of the 60 and x is pushed to 10; at f=b there is no row at all, so x falls to 0, unless zero-fill is asked for as a second row under the complementary where, which puts the requirement back at f=b."""
            from tests.differential import differential

            spec = law_spec('x + y >= 60', dims=['f', 't'], objective='sum((-1) * x)', also=also)
            with differential(spec, DATA, lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=tolerance, abs=1e-9), (
                    f'the objective to a relative {tolerance}'
                )

        def test_absence_zero_says_at_the_entry_what_two_entries_said_at_the_rows(self):
            """missing: 0 builds the model the two complementary entries of the zero-filled case build: f=b keeps its row and x carries the 60."""
            from tests.differential import differential

            spec = override(
                law_spec('x + y >= 60', dims=['f', 't'], objective='sum((-1) * x)'), **{'variables.y.missing': 0}
            )
            with differential(spec, DATA, lp=True) as run:
                assert run.result.objective == pytest.approx(-140.0, rel=5e-10, abs=1e-9), (
                    'the objective to a relative 5e-10'
                )

    class TestADivisorAnExponentAndInfinity:
        """What a zero, a missing row or an infinite value does under a division or a power."""

        def test_an_infinite_value_on_a_constant_side_is_a_limit_that_never_binds(self):
            """`x <= inf` holds for every `x`, and each lane is solved alone because only the linopy lane drops the row."""
            from tests.oracle import pd, specsolve_linopy

            spec = {
                'dimensions': {'f': {'dtype': 'str'}},
                'parameters': {'d': {'dims': ['f']}, 'h': {'dims': ['f']}},
                'variables': {'x': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 100}}},
                'constraints': {'c': {'dims': ['f'], 'expression': 'x <= h'}},
                'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
            }
            over_f = pd.Index(['a', 'b'], name='f')
            data = {
                'f': ['a', 'b'],
                'd': pd.Series([2.0, 0.0], index=over_f),
                'h': pd.Series([5.0, float('inf')], index=over_f),
            }
            with sps.solve(spec, data) as result:
                assert result.objective == pytest.approx(105.0, rel=RTOL), (
                    'the infinite row never binds on the relational lane'
                )
            linopy_model = specsolve_linopy.build(schema_of(spec).expand(), data)
            linopy_model.solve(solver_name='highs', output_flag=False)
            assert float(linopy_model.objective.value) == pytest.approx(105.0, rel=RTOL), 'nor on the linopy lane'

        def test_an_infinite_value_in_a_table_is_a_limit_that_never_binds(self):
            """x <= inf holds for every x, so x at b runs to its bound of 100 beside a at its 5."""
            spec = spec_mapping("""
dimensions:
  f: {dtype: str}
parameters:
  h: {dims: [f]}
variables:
  x: {dims: [f], bounds: {lower: 0, upper: 100}}
constraints:
  c: {dims: [f], expression: x <= h}
objective: {sense: maximize, expression: sum(x)}
""")
            sources = {'f': ['a', 'b'], 'h': pl.DataFrame({'f': ['a', 'b'], 'value': [5.0, float('inf')]})}
            with sps.solve(spec, sources) as result:
                assert result.objective == pytest.approx(105.0, rel=1e-9, abs=1e-9), 'the infinite row never binds'

        @pytest.mark.parametrize(
            'patch',
            [
                pytest.param({}, id='a-quotient'),
                pytest.param({'constraints.c.expression': 'x / (d ** 2) <= 10'}, id='a-power'),
                pytest.param(
                    {
                        'variables.x.bounds.lower': 1,
                        'constraints.c.expression': 'x <= 10',
                        'objective.sense': 'minimize',
                        'objective.expression': 'sum(x / d, over=f)',
                    },
                    id='the-objective',
                ),
                pytest.param(
                    {'parameters.h': {'dims': ['f']}, 'constraints.c.expression': 'x <= h / d'}, id='a-constant-side'
                ),
                pytest.param(
                    {
                        'parameters.active': {'dims': ['f'], 'dtype': 'bool', 'missing': False},
                        'constraints.c.where': 'active',
                    },
                    id='a-mask-that-does-not-read-d',
                ),
            ],
        )
        def test_a_divisor_that_a_missing_row_makes_zero_is_refused_at_load(self, patch):
            """mathspec refuses the divisor before any data arrives, and a mask that reads another name guards nothing it can see (#312)."""
            spec = override(DIVISOR, **{'parameters.d.missing': 0, **patch})
            with pytest.raises(sps.errors.SchemaError, match="the divisor contains 'd', which is declared missing: 0"):
                sps.check(spec)

        def test_a_missing_row_under_a_divisor_reads_as_its_zero(self):
            """1 + d is 1 where d has no row, so the quotient divides by 1 there; x <= 10 * 3 at a and 10 * 1 at b."""
            from tests.differential import differential

            spec = override(DIVISOR, **{'parameters.d.missing': 0, 'constraints.c.expression': 'x / (1 + d) <= 10'})
            with differential(spec, _divisor_sources(2.0), lp=True) as run:
                assert run.result.objective == pytest.approx(40.0, rel=1e-9, abs=1e-9), (
                    'x stops at 10 * 3 at a and 10 * 1 at b'
                )

        @pytest.mark.parametrize(
            ('patch', 'objective'),
            [
                pytest.param({'constraints.c.where': 'd'}, 120.0, id='a-condition-on-the-row'),
                pytest.param({'variables.x.where': 'd'}, 20.0, id='a-condition-on-the-variable'),
            ],
        )
        def test_a_sparse_divisor_has_an_escape(self, patch, objective):
            """Either spelling of "this coordinate has no row" lifts the refusal."""
            from tests.differential import differential

            spec = override(DIVISOR, **{'parameters.d.missing': 0, **patch})
            with differential(spec, _divisor_sources(2.0), lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the condition lifts the refusal and drops the row or the variable at b'
                )

        def test_a_sparse_divisor_on_a_constant_side_has_the_same_escape(self):
            """A row the divisor's own presence leaves absent divides only where it has a row; a binds at 5 and b runs to its bound."""
            from tests.differential import differential

            spec = override(
                DIVISOR,
                **{
                    'parameters.d.missing': 0,
                    'parameters.h': {'dims': ['f']},
                    'constraints.c.expression': 'x <= h / d',
                    'constraints.c.where': 'd',
                },
            )
            with differential(spec, _divisor_sources(2.0, h=_over_f(10.0, 10.0)), lp=True) as run:
                assert run.result.objective == pytest.approx(105.0, rel=1e-9, abs=1e-9), (
                    'a binds at 5 and b runs to its bound'
                )

        @pytest.mark.parametrize(
            'patch',
            [
                pytest.param({}, id='a-term'),
                pytest.param({'constraints.c.expression': 'x * d / d <= 10'}, id='a-term-zero-over-zero'),
                pytest.param({'constraints.c.expression': 'x / (2 - d) <= 10'}, id='a-divisor-that-adds-up-to-zero'),
                pytest.param(
                    {'expressions.e': WORTH_ZERO_BELOW_ONE, 'constraints.c.expression': 'x / e <= 10'},
                    id='a-case-worth-zero',
                ),
            ],
        )
        def test_a_zero_divisor_under_a_variable_is_refused_on_both_lanes(self, patch):
            """A zero divisor under a variable leaves no coefficient, so it is refused and counted, and no row of d is asked for (#1892, #2064)."""
            from tests.differential import both_lanes_refuse

            refusal = both_lanes_refuse(
                override(DIVISOR, **patch), _divisor_sources(2.0, 0.0), re.escape("where the model divides by 'd'")
            )
            assert '1 value(s) are not finite' in refusal, f'the refusal does not count the quotient: {refusal}'
            assert 'missing rows' not in refusal, f'the refusal asks for a row of d: {refusal}'

        def test_a_zero_divisor_in_the_objective_is_refused_on_both_lanes(self):
            """sum(x * d / d) with d zero at b solved optimal with a NaN objective (#1892)."""
            from tests.differential import both_lanes_refuse

            spec = override(
                DIVISOR,
                **{
                    'variables.x.bounds.lower': 1,
                    'constraints.c.expression': 'x <= 10',
                    'objective.sense': 'minimize',
                    'objective.expression': 'sum(x * d / d, over=f)',
                },
            )
            both_lanes_refuse(
                spec,
                _divisor_sources(2.0, 0.0),
                re.escape("1 value(s) are not finite where the model divides by 'd'"),
            )

        @pytest.mark.parametrize(
            ('patch', 'sources'),
            [
                pytest.param(
                    {'parameters.h': {'dims': ['f']}, 'constraints.c.expression': 'x <= h / d'},
                    _divisor_sources(2.0, 0.0, h=_over_f(10.0, 10.0)),
                    id='a-constant-over-zero',
                ),
                pytest.param(
                    {'parameters.h': {'dims': ['f']}, 'constraints.c.expression': 'x <= h / d'},
                    _divisor_sources(2.0, 0.0, h=_over_f(10.0, 0.0)),
                    id='zero-over-zero',
                ),
                pytest.param(
                    {
                        'parameters.h': {'dims': ['f']},
                        'expressions.e': WORTH_ZERO_BELOW_ONE,
                        'constraints.c.expression': 'x <= h / e',
                    },
                    _divisor_sources(2.0, 0.0, h=_over_f(10.0, 10.0)),
                    id='a-case-worth-zero',
                ),
                pytest.param(
                    {'parameters.r': {'dims': []}, 'constraints.c.expression': 'x <= 10 / r'},
                    _divisor_sources(2.0, 5.0, r=0.0),
                    id='no-dimensions',
                ),
            ],
        )
        def test_a_zero_divisor_on_a_constant_side_is_refused_on_both_lanes(self, patch, sources):
            """h / 0 is infinite and 0 / 0 is NaN; neither is a number the row can hold, and the refusal names the constraint (#1892)."""
            from tests.differential import both_lanes_refuse

            refusal = both_lanes_refuse(override(DIVISOR, **patch), sources, re.escape('value(s) are not finite'))
            assert re.search(r"^constraint 'c'", refusal), f'the refusal does not name the constraint: {refusal}'

        @pytest.mark.parametrize(
            ('patch', 'objective'),
            [
                pytest.param({'constraints.c.where': 'd != 0'}, 120.0, id='a-condition-on-the-row'),
                pytest.param({'variables.x.where': 'd != 0'}, 20.0, id='a-condition-on-the-variable'),
            ],
        )
        def test_a_zero_divisor_has_the_escape_a_sparse_one_has(self, patch, objective):
            """The refusal is keyed to the quotients built, so a condition that removes the zero lifts it."""
            from tests.differential import differential

            with differential(override(DIVISOR, **patch), _divisor_sources(2.0, 0.0), lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the condition lifts the refusal and drops the row or the variable at b'
                )

        def test_an_infinite_value_as_a_coefficient_is_refused(self):
            """A cost of inf reached the solver as a coefficient and the solve reported optimal at 0.0; only the relational lane is asked."""
            spec = override(DIVISOR, **{'objective.expression': 'sum(x * d, over=f)'})
            with pytest.raises(
                sps.errors.DataError, match=re.escape('objective: 1 value(s) are not finite: a divisor is zero there')
            ):
                sps.build(spec, _divisor_sources(2.0, float('inf'))).close()

        def test_a_zero_divisor_in_the_objective_constant_is_refused(self):
            """sum(x) + 5 / r would report an infinite objective; the linopy lane refuses any objective constant (#894)."""
            spec = override(DIVISOR, **{'parameters.r': {'dims': []}, 'objective.expression': 'sum(x, over=f) + 5 / r'})
            with pytest.raises(
                sps.errors.DataError,
                match=re.escape("objective: 1 value(s) are not finite where the model divides by 'r'"),
            ):
                sps.build(spec, _divisor_sources(2.0, 5.0, r=0.0)).close()

        def test_a_covered_divisor_builds_and_binds(self):
            """With a row at every coordinate, the quotient builds and the row binds on both lanes."""
            from tests.differential import differential

            with differential(DIVISOR, _divisor_sources(2.0, 5.0), lp=True) as run:
                assert run.result.objective == pytest.approx(70.0, rel=1e-9, abs=1e-9), (
                    'x stops at 10 * 2 at a and 10 * 5 at b'
                )


class TestRefusals:
    class TestADivisorAnExponentAndInfinity:
        """What a zero, a missing row or an infinite value does under a division or a power."""

        def test_a_zero_divisor_under_a_product_in_the_objective_is_refused(self):
            """The objective's products of two variables are checked as its single variables are, and the refusal names the divisor."""
            spec = override(
                DIVISOR,
                **{
                    'constraints.c.expression': 'x <= 10',
                    'objective.sense': 'minimize',
                    'objective.expression': 'sum(x * x / d, over=f)',
                },
            )
            with pytest.raises(
                sps.errors.DataError,
                match=re.escape("objective: 1 value(s) are not finite where the model divides by 'd'"),
            ):
                sps.build(spec, _divisor_sources(2.0, 0.0)).close()

        def test_an_infinite_value_as_a_coefficient_of_a_product_is_refused(self):
            """A product of two variables is checked as a single variable is, so an infinite coefficient of x·x is refused by the constraint's name."""
            spec = override(DIVISOR, **{'constraints.c.expression': 'x * x * d <= 10'})
            with pytest.raises(sps.errors.DataError, match=re.escape('value(s) are not finite')) as refused:
                sps.build(spec, _divisor_sources(2.0, float('inf'))).close()
            assert re.search(r"^constraint 'c'", str(refused.value)), 'the refusal names the constraint'

        def test_a_sparse_divisor_under_a_summed_divisor_is_refused_at_load(self):
            """w / d under a sum is a divisor's divisor, and its missing 0 is refused at load like any other."""
            spec = override(
                WHOLE_SUM,
                **{
                    'parameters.d': {'dims': ['g'], 'missing': 0},
                    'constraints.c': {'dims': ['t'], 'expression': 'x / sum(w / d, over=g) >= 1'},
                },
            )
            with pytest.raises(sps.errors.SchemaError, match="the divisor contains 'd', which is declared missing: 0"):
                sps.check(spec)


class TestEdgeCases:
    class TestTwoSpellingsBuildOneModelExactlyWhereAbsenceAgrees:
        @pytest.mark.parametrize(
            ('left', 'right', 'same'),
            [
                pytest.param(
                    'sum(x + w * x, over=f) <= 120', 'sum(w * x + x, over=f) <= 120', True, id='commutative-add'
                ),
                pytest.param(
                    'sum((x + w * x) + x, over=f) <= 120', 'sum(x + (w * x + x), over=f) <= 120', True, id='associative'
                ),
                pytest.param(
                    'sum(x - w * x, over=f) <= 120', 'sum(x + (-1) * w * x, over=f) <= 120', True, id='subtraction'
                ),
                pytest.param(
                    'sum(w * (x + x), over=f) <= 120', 'sum(w * x + w * x, over=f) <= 120', True, id='distributive'
                ),
                pytest.param(
                    'sum((x + x) / w, over=f) <= 120', 'sum(x / w + x / w, over=f) <= 120', True, id='over-a-divisor'
                ),
                pytest.param(
                    "sum(shift(shift(x, along=t, offset=1, edge='wrap'), along=t, offset=-1, edge='wrap'), over=f) <= 120",
                    'sum(x, over=f) <= 120',
                    True,
                    id='cyclic-shift-is-invertible',
                ),
                pytest.param(
                    'sum(y + w * y, over=f) <= 120',
                    'sum(w * y + y, over=f) <= 120',
                    True,
                    id='commutative-under-absence',
                ),
                pytest.param(
                    'sum(x - shift(x, along=t, offset=1), over=f) <= 10',
                    'sum(x - shift(x, along=t, offset=1, edge=0), over=f) <= 10',
                    False,
                    id='a-bare-shift-drops-the-first-row-a-filled-one-keeps-it-#289',
                ),
            ],
        )
        def test_the_two_spellings_agree_exactly_when_they_are_one_model(self, left, right, same):
            """A law builds the same model; a non-law, equal in ordinary algebra, deliberately does not."""
            agree = _objective_of(left) == pytest.approx(_objective_of(right), rel=RTOL)
            assert agree is same, 'a law agrees, and a non-law cannot, since its spellings carry different absences'

        def test_a_sum_skips_a_parameter_where_a_narrowed_operand_beside_it_is_absent(self):
            """y + w is absent at f=b for every t, so each row keeps w[a] alone and caps y[a, t] at 8, not at 5 (#1782)."""
            from tests.differential import differential

            with differential(_spec('sum(y + w, over=f) <= 10', objective='sum(y)'), DATA, lp=True) as run:
                assert run.result.objective == pytest.approx(16.0, rel=1e-9, abs=1e-9), (
                    'each row keeps w[a] alone, so y[a, t] stops at 8'
                )

        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('sum(x + y, over=f, by=grp[g]) <= 120', 640.0, id='together'),
                pytest.param('sum(x, over=f, by=grp[g]) + sum(y, over=f, by=grp[g]) <= 120', 480.0, id='apart'),
            ],
        )
        def test_sum_does_not_distribute_over_addition_either(self, expression, objective):
            """A grouped sum is a reduction, so the non-law applies to it unchanged (#314)."""
            from tests.differential import differential

            spec = override(WIDE_GROUPED, **{'constraints.c': {'dims': ['g', 't'], 'expression': expression}})
            sources = _wide_sources() | {
                'grp': pl.DataFrame({'f': ['a', 'b', 'c', 'd'], 'g': ['g0', 'g0', 'g1', 'g1']}),
                'g': ['g0', 'g1'],
            }
            with differential(spec, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the grouped sum skips the absent coordinates together and keeps them apart'
                )

        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('sum(x + y + v, over=f) <= 120', 640.0, id='together'),
                pytest.param('sum(x, over=f) + sum(y, over=f) + sum(v, over=f) <= 120', 240.0, id='apart'),
            ],
        )
        def test_two_conditions_intersect_rather_than_applying_one_at_a_time(self, expression, objective):
            """Three operands under two conditions; the term needs all of them, so it exists only at a and c."""
            from tests.differential import differential

            spec = override(WIDE, **{'constraints.c': {'dims': ['t'], 'expression': expression}})
            with differential(spec, _wide_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the term exists at a and c alone together, and the cap binds the total apart'
                )

        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('sum(w * x + y, over=f) <= 120', 320.0, id='together'),
                pytest.param('sum(w * x, over=f) + sum(y, over=f) <= 120', 120.0, id='apart'),
            ],
        )
        def test_a_broadcast_coefficient_does_not_move_where_the_term_exists(self, expression, objective):
            """A coefficient is not absence, so the separation comes from y alone."""
            from tests.differential import differential

            spec = override(WIDE, **{'constraints.c': {'dims': ['t'], 'expression': expression}})
            with differential(spec, _wide_sources(), lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the separation comes from y alone'
                )

        def test_a_condition_on_a_dim_the_reduction_does_not_touch_still_propagates(self):
            """The condition is on t and the reduction over f; at t=0 the row binds, at t=1 the term is absent and both x are free."""
            from tests.differential import differential

            spec = override(
                OVER_TWO,
                **{
                    'parameters': {'tgate': {'dims': ['t'], 'dtype': 'bool', 'missing': False}},
                    'variables.x': {'dims': ['f', 't'], 'bounds': {'lower': 0, 'upper': 100}},
                    'variables.y': {'dims': ['f', 't'], 'where': 'tgate', 'bounds': {'lower': 0, 'upper': 50}},
                    'constraints.c': {'dims': ['t'], 'expression': 'sum(x + y, over=f) <= 120'},
                },
            )
            sources = {'tgate': pl.DataFrame({'t': [0], 'value': [True]}), 'f': ['a', 'b'], 't': [0, 1]}
            with differential(spec, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(320.0, rel=1e-9, abs=1e-9), (
                    'the row binds at t=0, and both x are free at t=1'
                )

        def test_shift_created_absence_reaches_a_reduction_like_any_other(self):
            """v is read only under the bare shift, so at t=0 the term vacates and both x stay at 100; at t=1 the row binds (#289, #291)."""
            from tests.differential import differential

            spec = override(
                OVER_TWO,
                **{
                    'parameters': {},
                    'variables.x': {'dims': ['f', 't'], 'bounds': {'lower': 0, 'upper': 100}},
                    'variables.v': {'dims': ['f', 't'], 'bounds': {'lower': 0, 'upper': 100}},
                    'constraints.c': {
                        'dims': ['t'],
                        'expression': 'sum(x + shift(v, along=t, offset=1), over=f) <= 120',
                    },
                },
            )
            with differential(spec, {'f': ['a', 'b'], 't': [0, 1]}, lp=True) as run:
                assert run.result.objective == pytest.approx(320.0, rel=1e-9, abs=1e-9), (
                    'both x stay at 100 at t=0, and the row binds at t=1'
                )

    class TestTwoSpellingsAlgebraEquatesBuildOneModelOnBothLanesAndInTheFile:
        """Two spellings ordinary algebra equates build one model."""

        @pytest.mark.parametrize(('left', 'right'), LAWS)
        def test_the_two_spellings_build_the_same_model(self, left, right):
            assert _objective_on_both_lanes(left) == pytest.approx(_objective_on_both_lanes(right), rel=RTOL), (
                'the two spellings reach one objective on both lanes and in the LP file'
            )

    class TestADivisorAnExponentAndInfinity:
        """What a zero, a missing row or an infinite value does under a division or a power."""

        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('x <= 2 ** e', 5.0, id='on-a-constant-side'),
                pytest.param('x * 2 ** e <= 10', 12.5, id='beside-a-variable'),
            ],
        )
        def test_an_exponent_a_case_makes_zero_raises_to_one(self, expression, objective):
            """e is 0 at b, so 2 ** e is 1 there and not the null a case worth the literal 0 was read as."""
            from tests.differential import differential

            spec = override(DIVISOR, **{'expressions.e': WORTH_ZERO_BELOW_ONE, 'constraints.c.expression': expression})
            with differential(spec, _divisor_sources(2.0, 0.0), lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    '2 ** e is 1 at b, not a null'
                )

        @pytest.mark.parametrize(
            ('expression', 'objective'),
            [
                pytest.param('x / sum(w, over=g) >= 1', 3.0, id='a-divisor'),
                pytest.param('x >= 6 / sum(w, over=g)', 2.0, id='a-divisor-on-the-constant-side'),
            ],
        )
        def test_an_operand_that_is_a_sum_is_taken_whole(self, expression, objective):
            """Division and a power do not distribute over a sum, so the sum is added up, to 3, before either reads it (#1777)."""
            from tests.differential import differential

            spec = override(WHOLE_SUM, **{'constraints.c': {'dims': ['t'], 'expression': expression}})
            sources = {'g': ['a', 'b'], 't': [0], 'w': pl.DataFrame({'g': ['a', 'b'], 'value': [2.0, 1.0]})}
            with differential(spec, sources, lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the sum is taken whole, as 3'
                )

        def test_a_divisor_over_a_missing_row_under_a_folded_coefficient_reads_the_declared_zero(self):
            """`e` is `missing: 0` with no row at 1, so `b / (1 + e)` is 4 / 1 there and the row is `x * (4 + 4) <= 10`."""
            sources = {
                'i': [0, 1, 2],
                'a': pl.DataFrame({'i': [0, 1, 2], 'value': [3.0, 4.0, 5.0]}),
                'b': pl.DataFrame({'i': [0, 1, 2], 'value': [1.0, 4.0, 2.0]}),
                'e': pl.DataFrame({'i': [0, 2], 'value': [2.0, 4.0]}),
            }
            with sps.solve(FOLDED_COEFFICIENT, sources) as result:
                assert in_coordinate_order(result.primal('x')) == pytest.approx(
                    [3.0, 1.25, 1.8518518518518519], rel=1e-9, abs=1e-9
                ), 'x is 10 over 3 + 1/3, 4 + 4 and 5 + 2/5'
