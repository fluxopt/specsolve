"""What attaching refuses and takes, which rows exist, and where this lane differs from the linopy one by design."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import by_coordinate, in_coordinate_order, override, spec_mapping

#: A bound read off a parameter that declares a zero for the coordinate it has no row at.
DEFAULT_CAP = spec_mapping("""
dimensions:
  i: {dtype: int}
parameters:
  cap: {dims: [i], missing: 0}
variables:
  x: {dims: [i], bounds: {lower: 0, upper: cap}}
constraints:
  c: {dims: [i], expression: x >= 0}
objective: {sense: maximize, expression: 'sum(x, over=i)'}
""")

#: A parameter with no dimensions, read as a bound and a cost.
SCALAR = spec_mapping("""
dimensions:
  i: {dtype: int}
parameters:
  s: {dims: []}
variables:
  x: {dims: [i], bounds: {lower: 0, upper: s}}
constraints:
  floor: {dims: [i], expression: x >= 1}
objective: {sense: minimize, expression: 'sum(x * s, over=i)'}
""")

#: A model over a dimension called ``n``.
NAMED_N = spec_mapping("""
dimensions:
  n: {dtype: int}
parameters:
  cost: {dims: [n]}
variables:
  x: {dims: [n], bounds: {lower: 0, upper: 5}}
constraints:
  c: {dims: [n], expression: x <= 5}
objective: {sense: maximize, expression: sum(x * cost)}
""")

#: A cost and a cap over string labels, the cost read as zero where it has no row.
LABELLED = spec_mapping("""
dimensions:
  f: {dtype: str}
parameters:
  cost: {dims: [f], missing: 0}
  cap: {dims: [f]}
variables:
  x: {dims: [f], bounds: {lower: 0, upper: cap}}
constraints:
  k: {dims: [f], expression: x <= cap}
objective: {sense: maximize, expression: sum(x * cost)}
""")

#: A row whose where names a label no data declares.
UNDECLARED_LABEL = spec_mapping("""
dimensions:
  node: {dtype: str}
parameters:
  cap: {dims: [node]}
variables:
  x: {dims: [node], bounds: {lower: 0, upper: cap}}
constraints:
  k: {dims: [node], where: node == 'zzz', expression: x >= cap}
objective: {sense: minimize, expression: 'sum(x, over=node)'}
""")

#: A constraint named ``x`` beside the variable ``x``, after a variable ``pad`` that takes the first columns.
SHARED_NAME = spec_mapping("""
dimensions:
  i: {dtype: int}
parameters:
  cap: {dims: [i]}
variables:
  pad: {dims: [i], bounds: {lower: 0, upper: 0}}
  x: {dims: [i], bounds: {lower: 0}}
constraints:
  x: {dims: [i], expression: x >= cap}
objective: {sense: minimize, expression: 'sum(x, over=i)'}
""")

#: Two relations from a line to a bus, each of which may map a line to one bus only.
LINES = spec_mapping("""
dimensions:
  bus: {dtype: str}
  line: {}
relations:
  from: {key: line, values: bus}
  to: {key: line, values: bus}
parameters:
  cap: {dims: [line]}
variables:
  f: {dims: [line], bounds: {lower: 0, upper: cap}}
constraints:
  k: {dims: [line], expression: f <= cap}
objective: {sense: maximize, expression: sum(f)}
""")

#: A cap over a pair of buses.
BUS_PAIRS = spec_mapping("""
dimensions:
  from_bus: {dtype: str}
  to_bus: {dtype: str}
parameters:
  cap: {dims: [from_bus, to_bus]}
variables:
  f: {dims: [from_bus, to_bus], bounds: {lower: 0, upper: cap}}
objective: {sense: maximize, expression: sum(f)}
""")

#: A rate under an envelope of a size, which equal bounds pin for one entity and leave free for the other.
PINNED_REGIMES = spec_mapping("""
dimensions:
  f: {dtype: str}
parameters:
  relmax: {dims: [f]}
  size_lb: {dims: [f]}
  size_ub: {dims: [f]}
variables:
  rate: {dims: [f], bounds: {lower: 0, upper: 1000}}
  size: {dims: [f], bounds: {lower: size_lb, upper: size_ub}}
constraints:
  envelope: {dims: [f], expression: rate - relmax * size <= 0}
objective: {sense: maximize, expression: 'sum(rate, over=f)'}
""")

#: ``x`` absent at ``t=2``, beside a constant ``d`` over every ``t``, under a balance a test writes.
CONSTANT_BESIDE_A_TERM = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
parameters:
  k: {dims: [t]}
  d: {dims: [t]}
  load: {dims: []}
variables:
  x: {dims: [t], where: t != 2, bounds: {lower: 0}}
objective: {sense: minimize, expression: 'sum(x, over=t)'}
""")

#: :data:`CONSTANT_BESIDE_A_TERM` with a group of each ``t`` declared.
ABSENT_SLOT = spec_mapping("""
dimensions:
  t: {dtype: int, ordered: true}
  r: {dtype: str}
relations:
  r_of: {key: t, values: r}
parameters:
  k: {dims: [t]}
  d: {dims: [t]}
  load: {dims: []}
variables:
  x: {dims: [t], where: t != 2, bounds: {lower: 0}}
objective: {sense: minimize, expression: 'sum(x, over=t)'}
""")


def balance(lhs: str) -> dict[str, object]:
    """The patch that adds the row ``bal``: *lhs* ``>= load``, with no dimensions."""
    return {'constraints.bal': {'dims': [], 'expression': f'{lhs} >= load'}}


def constant_beside_a_term_sources() -> dict[str, object]:
    """A unit coefficient and a unit constant at each of three ``t``, against a load of ten."""
    return {'k': [1.0, 1.0, 1.0], 'load': 10.0, 't': pl.DataFrame({'t': [0, 1, 2]}), 'd': [1.0, 1.0, 1.0]}


def absent_slot_sources() -> dict[str, object]:
    """A constant of 1, 10 and 100 at the three ``t``, the last in a group of its own, against a load of a thousand."""
    return {
        't': pl.DataFrame({'t': [0, 1, 2]}),
        'r_of': pl.DataFrame({'t': [0, 1, 2], 'r': ['n', 'n', 's']}),
        'r': ['n', 's'],
        'k': [1.0, 1.0, 1.0],
        'd': [1.0, 10.0, 100.0],
        'load': 1000.0,
    }


class TestContract:
    class TestWhatAttachingRefusesAndTakes:
        def test_a_bound_parameter_short_of_a_coordinate_reads_its_declared_zero(self) -> None:
            """cap is missing: 0, so x runs to 5 and 6, and at i=2, where cap has no row, is capped at 0."""
            sources = {'i': [0, 1, 2], 'cap': pl.DataFrame({'i': [0, 1], 'value': [5.0, 6.0]})}
            with sps.solve(DEFAULT_CAP, sources) as result:
                assert result.objective == pytest.approx(11.0, rel=1e-9, abs=1e-9), 'five and six'
                assert in_coordinate_order(result.primal('x')) == pytest.approx([5.0, 6.0, 0.0], rel=1e-9, abs=1e-9), (
                    'x by i'
                )

        def test_a_dimensionless_parameter_must_be_one_row(self) -> None:
            """No dimensions means one value broadcast by joining on nothing, so a second row would multiply rows and is refused (#166)."""
            with pytest.raises(sps.errors.DataError, match=r"parameter 's' .* its source has 2 rows"):
                sps.build(SCALAR, {'s': pl.DataFrame({'value': [1.0, 1.0]})}).close()

        def test_a_dimensionless_parameter_of_one_row_still_builds(self) -> None:
            """The control, the shape the check exists to let through; x is 1 at both coordinates of i, times s."""
            with sps.solve(SCALAR, {'i': [0, 1], 's': pl.DataFrame({'value': [10.0]})}) as result:
                assert result.objective == pytest.approx(20.0, rel=1e-9, abs=1e-9), 'one at each i, times ten'
                assert in_coordinate_order(result.primal('x')) == pytest.approx([1.0, 1.0], rel=1e-9, abs=1e-9), (
                    'x by i'
                )

        def test_a_dimension_with_no_labels_is_refused_rather_than_taking_them_from_the_data(self) -> None:
            """Labels read out of the parameters would be the definition, so a mistyped one could not be told from a new one."""
            sources = {
                'cost': pl.DataFrame({'f': ['a', 'b'], 'value': [1.0, 2.0]}),
                'cap': pl.DataFrame({'f': ['a', 'b'], 'value': [5.0, 5.0]}),
            }
            with pytest.raises(sps.errors.DataError, match="dimension 'f' has no labels"):
                sps.solve(LABELLED, sources).close()

        def test_a_dimension_handed_its_labels_as_a_table_solves(self) -> None:
            """Handed its labels as a table, the same data solves."""
            sources = {
                'cost': pl.DataFrame({'f': ['a', 'b'], 'value': [1.0, 2.0]}),
                'cap': pl.DataFrame({'f': ['a', 'b'], 'value': [5.0, 5.0]}),
                'f': pl.DataFrame({'f': ['a', 'b']}),
            }
            with sps.solve(LABELLED, sources) as result:
                assert result.objective == pytest.approx(15.0, rel=1e-9, abs=1e-9), 'five of a at 1 and of b at 2'

        def test_a_label_the_dimension_has_solves(self) -> None:
            """The control for the typo below."""
            sources = {
                'f': ['a', 'b'],
                'cost': pl.DataFrame({'f': ['a', 'b'], 'value': [1.0, 2.0]}),
                'cap': pl.DataFrame({'f': ['a', 'b'], 'value': [5.0, 5.0]}),
            }
            with sps.solve(LABELLED, sources) as result:
                assert result.objective == pytest.approx(15.0, rel=1e-9, abs=1e-9), 'five of a at 1 and of b at 2'

        def test_a_label_the_dimension_does_not_have_is_refused(self) -> None:
            """b mistyped as zz would leave b a zero cost and solve to 5.0 where 15.0 is right, so the refusal names the label (#350)."""
            sources = {
                'f': ['a', 'b'],
                'cost': pl.DataFrame({'f': ['a', 'zz'], 'value': [1.0, 2.0]}),
                'cap': pl.DataFrame({'f': ['a', 'b'], 'value': [5.0, 5.0]}),
            }
            with pytest.raises(sps.errors.DataError) as refused:
                sps.solve(LABELLED, sources).close()
            for words in ("'zz'", 'typo'):
                assert words in str(refused.value), f'the refusal says {words}: {refused.value}'

        def test_a_missing_row_is_still_only_sparse(self) -> None:
            """A row that is absent reads as a zero coefficient; only a row that is present and unaddressable is a typo."""
            sources = {
                'f': ['a', 'b'],
                'cost': pl.DataFrame({'f': ['a'], 'value': [1.0]}),
                'cap': pl.DataFrame({'f': ['a', 'b'], 'value': [5.0, 5.0]}),
            }
            with sps.solve(LABELLED, sources) as result:
                assert result.objective == pytest.approx(5.0, rel=1e-9, abs=1e-9), 'five of a at 1, and b costs nothing'

        def test_a_column_name_outside_the_declared_dims_is_an_error(self) -> None:
            """Refused by attaching, which asks it of a parquet path as well as a table, in one wording."""
            cap = pl.DataFrame(
                {
                    'banana': ['n1', 'n2', 'n1', 'n2'],
                    'to_bus': ['n1', 'n1', 'n2', 'n2'],
                    'value': [1.0, 5.0, 500.0, 1.0],
                }
            )
            with pytest.raises(sps.errors.DataError, match='is missing columns'):
                sps.build(BUS_PAIRS, {'cap': cap}).close()

    class TestWhichRowsAndColumnsExist:
        def test_a_where_naming_an_undeclared_label_admits_nothing(self) -> None:
            """A quoted label the dimension does not carry holds nowhere, compared as a string since the Enum would refuse the stranger."""
            sources = {'node': ['a', 'b'], 'cap': pl.DataFrame({'node': ['a', 'b'], 'value': [1.0, 2.0]})}
            with sps.solve(UNDECLARED_LABEL, sources) as result:
                assert result.metrics.rows == 0, 'no node is called zzz'
                assert result.objective == 0.0

        def test_a_variable_and_a_constraint_may_share_a_name(self) -> None:
            """Columns and rows are numbered apart, and pad pushes the variable's columns off the rows of the constraint named like it."""
            sources = {'i': [0, 1, 2], 'cap': pl.DataFrame({'i': [0, 1, 2], 'value': [1.0, 2.0, 3.0]})}
            with sps.solve(SHARED_NAME, sources) as result:
                assert in_coordinate_order(result.primal('x')) == pytest.approx([1.0, 2.0, 3.0], rel=1e-9, abs=1e-9), (
                    'the variable x meets its cap'
                )
                assert in_coordinate_order(result.primal('pad')) == pytest.approx(
                    [0.0, 0.0, 0.0], rel=1e-9, abs=1e-9
                ), 'pad is pinned at zero'
                assert in_coordinate_order(result.dual('x')) == pytest.approx([1.0, 1.0, 1.0], rel=1e-9, abs=1e-9), (
                    'the constraint x binds at a unit price'
                )

        def test_equal_bounds_pin_a_variable_so_one_equation_covers_both_regimes(self) -> None:
            """Pinned at 10 the envelope is 0.8 * 10, and free to 50 it is 0.8 * 50, out of the one row."""
            from tests.differential import differential

            sources = {
                'f': ['fixed', 'sized'],
                'relmax': pl.DataFrame({'f': ['fixed', 'sized'], 'value': [0.8, 0.8]}),
                'size_lb': pl.DataFrame({'f': ['fixed', 'sized'], 'value': [10.0, 0.0]}),
                'size_ub': pl.DataFrame({'f': ['fixed', 'sized'], 'value': [10.0, 50.0]}),
            }
            with differential(PINNED_REGIMES, sources, lp=True) as run:
                assert by_coordinate(run.result.primal('rate')) == pytest.approx(
                    {('fixed',): 8.0, ('sized',): 40.0}, rel=1e-9, abs=1e-9
                ), 'rate by entity'

    class TestAConstantAtAnAbsentCoordinate:
        @pytest.mark.parametrize(
            ('lhs', 'objective'),
            [
                pytest.param('sum(x * k + d, over=t)', 989.0, id='sum-over'),
                pytest.param('sum(sum(x * k + d, over=t, by=r_of[r]), over=r)', 989.0, id='sum-by'),
                pytest.param('sum(shift(x * k + d, along=t, offset=1, edge=0), over=t)', 989.0, id='shift-forward'),
                pytest.param("sum(shift(x * k + d, along=t, offset=1, edge='wrap'), over=t)", 989.0, id='shift-wrap'),
                pytest.param('sum(at(sum(x * k + d, over=t, by=r_of[r]), by=r_of[r]), over=t)', 489.0, id='at'),
                pytest.param('sum(sum_back(x * k + d, along=t, window=2), over=t)', 489.0, id='sum-back'),
            ],
        )
        def test_a_constant_at_an_absent_coordinate_reads_the_same_on_both_lanes(
            self, lhs: str, objective: float
        ) -> None:
            """Every operator that moves along a dimension drops the constant with the term, and the linopy lane is the reference (#1142)."""
            from tests.differential import differential

            with differential(override(ABSENT_SLOT, **balance(lhs)), absent_slot_sources()) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the load less the constants the operator keeps'
                )


class TestRefusals:
    class TestWhatAttachingRefusesAndTakes:
        def test_a_dimensionless_parameter_of_no_rows_is_refused(self) -> None:
            """No dimensions means one value broadcast by joining on nothing, so a source of no rows is refused as one of two is (#166)."""
            with pytest.raises(sps.errors.DataError, match=r"parameter 's' .* its source has 0 rows"):
                sps.build(SCALAR, {'s': pl.DataFrame({'value': []})}).close()

        @pytest.mark.parametrize(
            ('cost', 'cap'),
            [
                pytest.param(
                    {'f': [None, 'b'], 'value': [1.0, 2.0]},
                    {'f': ['a', 'b'], 'value': [5.0, 5.0]},
                    id='a-cost-leading-with-a-null',
                ),
                pytest.param(
                    {'f': ['a', 'b'], 'value': [1.0, 2.0]},
                    {'f': [None, 'b'], 'value': [1.0, 2.0]},
                    id='a-bound-leading-with-a-null',
                ),
                pytest.param(
                    {'f': ['a', 'b'], 'value': [1.0, 2.0]},
                    {'f': ['b', None], 'value': [1.0, 2.0]},
                    id='a-bound-ending-with-a-null',
                ),
            ],
        )
        def test_a_null_label_is_refused(self, cost: dict, cap: dict) -> None:
            """A null label is refused like any label the dimension does not have, and named, where it once joined nothing."""
            sources = {'f': ['a', 'b'], 'cost': pl.DataFrame(cost), 'cap': pl.DataFrame(cap)}
            with pytest.raises(sps.errors.DataError, match='None'):
                sps.solve(LABELLED, sources).close()

        def test_every_multi_valued_coordinate_is_named_at_once(self) -> None:
            """The pass is over the relation's rows, so both lines it maps twice arrive in one count and one refusal (#273)."""
            sources = {
                'cap': pl.DataFrame({'line': ['l1', 'l2'], 'value': [1.0, 1.0]}),
                'line': pl.DataFrame({'line': ['l1', 'l2']}),
                'bus': ['b1', 'b2'],
                'from': pl.DataFrame({'line': ['l1', 'l1', 'l2', 'l2'], 'bus': ['b1', 'b2', 'b1', 'b2']}),
                'to': pl.DataFrame({'line': ['l1', 'l2'], 'bus': ['b2', 'b1']}),
            }
            with pytest.raises(sps.errors.DataError) as refused:
                sps.solve(LINES, sources).close()
            for line in ('l1', 'l2'):
                assert line in str(refused.value), f'the refusal names {line}: {refused.value}'


class TestEdgeCases:
    class TestWhatAttachingRefusesAndTakes:
        def test_a_dimension_named_n_is_still_a_legal_dimension(self) -> None:
            """The duplicate-row check counts rows beside the dimensions it grouped by, and its count column may not claim the name n."""
            sources = {'n': [1, 2], 'cost': pl.DataFrame({'n': [1, 2], 'value': [1.0, 2.0]})}
            with sps.solve(NAMED_N, sources) as result:
                assert result.objective == pytest.approx(15.0, rel=1e-9, abs=1e-9), 'five at 1 and five at 2'

        def test_a_doubled_row_under_a_dimension_named_n_is_still_refused(self) -> None:
            """The check the column belongs to still catches its own case."""
            sources = {'n': [1, 2], 'cost': pl.DataFrame({'n': [1, 1, 2], 'value': [1.0, 9.0, 2.0]})}
            with pytest.raises(sps.errors.DataError, match="parameter 'cost'"):
                sps.build(NAMED_N, sources).close()

    class TestAConstantAtAnAbsentCoordinate:
        @pytest.mark.parametrize(
            ('patch', 'sources', 'objective'),
            [
                pytest.param(balance('sum(x * k + d, over=t)'), {}, 8.0, id='sum-over'),
                pytest.param(
                    balance('sum(sum(x * k + d, over=t, by=r_of[r]), over=r)')
                    | {'dimensions.r': {'dtype': 'str'}, 'relations': {'r_of': {'key': 't', 'values': 'r'}}},
                    {'r': ['n', 's'], 'r_of': pl.DataFrame({'t': [0, 1, 2], 'r': ['n', 'n', 's']})},
                    8.0,
                    id='sum-by',
                ),
                pytest.param(balance('sum(shift(x * k + d, along=t, offset=1, edge=0), over=t)'), {}, 8.0, id='shift'),
                pytest.param(balance('sum(sum_back(x * k + d, along=t, window=2), over=t)'), {}, 3.0, id='sum-back'),
            ],
        )
        def test_the_rewrite_the_lane_gap_names_reaches_the_answer(
            self, patch: dict, sources: dict, objective: float
        ) -> None:
            """Declared over the dimension, the constant has its rows and reaches the linopy lane's answer for the file as written (#1137)."""
            spec = override(CONSTANT_BESIDE_A_TERM, **patch)
            with sps.solve(spec, constant_beside_a_term_sources() | sources) as result:
                assert result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the load less the constants the operator keeps'
                )

        @pytest.mark.parametrize(
            ('lhs', 'objective'),
            [pytest.param('sum(shift(x * k + d, along=t, offset=-1, edge=0), over=t)', 990.0, id='shift-back')],
        )
        def test_a_constant_at_an_absent_coordinate_reads_the_same_on_both_lanes(
            self, lhs: str, objective: float
        ) -> None:
            """Every operator that moves along a dimension drops the constant with the term, and the linopy lane is the reference (#1142)."""
            from tests.differential import differential

            with differential(override(ABSENT_SLOT, **balance(lhs)), absent_slot_sources()) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), (
                    'the load less the constants the operator keeps'
                )
