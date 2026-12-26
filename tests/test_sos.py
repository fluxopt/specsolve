"""``sos:`` at load and in what a sink is handed: the optimum, the written section, and a model kept as sets.

What a reader refuses of a set is in ``test_readers.py``.
"""

from __future__ import annotations

import re
import warnings
from typing import TYPE_CHECKING

import polars as pl
import pytest
from mathspec import override, to_spec

import specsolve as sps
from specsolve._sinks import SOLVERS
from specsolve.errors import SpecsolveWarning
from tests.helpers import EXAMPLES_DIR, solve_written_file
from tests.models import (
    SOS_DATA,
    SOS_SITES,
    SOS_SIZES,
    sos_best,
    sos_spec,
)

if TYPE_CHECKING:
    from mathspec.spec import Spec

SOS_YAML = EXAMPLES_DIR / 'sos.yaml'


#: A row that does not bind, beside the set, so the answer has rows to price.
ROW = {'constraints': {'total': {'dims': [], 'expression': 'sum(take) <= 100'}}}
WITH_A_ROW = override(sos_spec(2), [ROW])

SET_SOLVERS = ['gurobi', 'xpress']

#: A concave curve per generator of ``examples/sos.yaml``, so the hull undercuts it and the set bears load.
CURVE_X = {'cheap': [0.0, 40.0, 100.0], 'mid': [0.0, 60.0, 120.0]}
CURVE_Y = {'cheap': [0.0, 30.0, 55.0], 'mid': [0.0, 50.0, 85.0]}
LOADS = [30.0, 95.0, 140.0, 190.0]


def _installed(solver_name: str) -> None:
    if not SOLVERS[solver_name].is_available():
        pytest.skip(f'{solver_name} is not installed here')


def _curve_sources() -> dict[str, pl.DataFrame]:
    breakpoints = [{'generator': g, 'bp': k, 'value': v} for g, values in CURVE_X.items() for k, v in enumerate(values)]
    costs = [{'generator': g, 'bp': k, 'value': v} for g, values in CURVE_Y.items() for k, v in enumerate(values)]
    return {
        'generator': pl.DataFrame({'generator': list(CURVE_X)}),
        'snapshot': pl.DataFrame({'snapshot': range(len(LOADS))}),
        'bp': pl.DataFrame({'bp': range(len(next(iter(CURVE_X.values()))))}),
        'p_max': pl.DataFrame({'generator': list(CURVE_X), 'value': [xs[-1] for xs in CURVE_X.values()]}),
        'load': pl.DataFrame({'snapshot': range(len(LOADS)), 'value': LOADS}),
        'bp_x': pl.DataFrame(breakpoints),
        'bp_y': pl.DataFrame(costs),
    }


def _interpolated(generator: str, dispatched: float) -> float:
    xs, ys = CURVE_X[generator], CURVE_Y[generator]
    for left in range(len(xs) - 1):
        if xs[left] - 1e-9 <= dispatched <= xs[left + 1] + 1e-9:
            share = (dispatched - xs[left]) / (xs[left + 1] - xs[left])
            return ys[left] + share * (ys[left + 1] - ys[left])
    raise AssertionError(f'{generator} dispatched {dispatched}, which is off its curve')


def _without_the_set() -> Spec:
    """``examples/sos.yaml`` written out as its weights, convexity and link rows, minus the set: the λ hull."""
    return override(
        SOS_YAML,
        [
            {
                'piecewise': {'cost_curve': None},
                'variables': {'lam': {'dims': ['snapshot', 'generator', 'bp'], 'bounds': {'lower': 0, 'upper': 1}}},
                'constraints': {
                    'convexity': {'dims': ['snapshot', 'generator'], 'expression': 'sum(lam, over=bp) == 1'},
                    'dispatch': {'dims': ['snapshot', 'generator'], 'expression': 'p == sum(lam * bp_x, over=bp)'},
                    'cost': {
                        'dims': ['snapshot', 'generator'],
                        'expression': 'op_cost == sum(lam * bp_y, over=bp)',
                    },
                },
            },
        ],
    )


class TestContract:
    class TestWhatTheSinksDoWithIt:
        @pytest.mark.parametrize(('sos_type', 'objective'), [(1, 14.0), (2, 26.0)], ids=['sos1', 'sos2'])
        def test_both_lanes_and_the_enumeration_agree(self, sos_type: int, objective: float) -> None:
            """The set written out restricts what the set restricts; both lanes and the LP file reach the enumerated optimum."""
            from tests.differential import differential

            with differential(sos_spec(sos_type), SOS_DATA, lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'the enumerated optimum'

        @pytest.mark.parametrize(('sos_type', 'objective'), [(1, 14.0), (2, 26.0)], ids=['sos1', 'sos2'])
        def test_the_native_sink_reaches_the_same_optimum(self, sos_type: int, objective: float) -> None:
            """Gurobi branches on the set where HiGHS is handed it written out, and both give one answer."""
            _installed('gurobi')
            with sps.solve(sos_spec(sos_type), SOS_DATA, solver_name='gurobi') as result:
                assert result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'the enumerated optimum'

        @pytest.mark.parametrize('solver_name', SET_SOLVERS)
        def test_an_update_that_adds_a_set_answers_as_a_fresh_build(self, solver_name: str) -> None:
            """The columns of a site more come with a set of their own, which a solver given the columns alone would not have."""
            _installed(solver_name)
            one = SOS_DATA | {'site': SOS_SITES[:1]}
            one |= {name: SOS_DATA[name].filter(pl.col('site') == SOS_SITES[0]) for name in ('value', 'cap')}
            with sps.build(sos_spec(1), one) as model:
                model.solve(solver_name=solver_name)
                got = model.update(SOS_DATA).solve(solver_name=solver_name)
                assert got.objective == pytest.approx(14.0, rel=1e-9, abs=1e-9), 'the enumerated optimum'

        def test_a_set_on_a_sink_with_no_concept_is_refused_naming_the_expansion(self) -> None:
            """Nothing is rewritten at the handoff; the way past is the expansion, which the sos1 case above solves, or another sink."""
            with pytest.raises(sps.errors.SpecsolveError, match='special-ordered sets') as refused:
                sps.solve(sos_spec(1), SOS_DATA)
            for words in ('expand()', 'gurobi'):
                assert words in str(refused.value), f'the refusal names {words}'

        def test_a_member_that_may_go_negative_is_held_at_zero_from_below(self) -> None:
            """The expansion links each member to its binary from both sides, so an unpicked one allowed down to -1 sits at zero."""
            from tests.differential import differential

            spec = override(
                sos_spec(1),
                [{'variables': {'take': {'dims': ['site', 'size'], 'bounds': {'lower': -1, 'upper': 'cap'}}}}],
            )
            with differential(spec, SOS_DATA) as run:
                assert run.result.objective == pytest.approx(14.0, rel=1e-9, abs=1e-9), 'no member is taken below zero'

        def test_the_three_regimes_have_different_optima(self):
            """A set that does not bind is satisfied by ignoring it, so the enumeration has to separate the regimes."""
            assert (sos_best(None), sos_best(2), sos_best(1)) == (39.0, 26.0, 14.0), (
                'the enumeration no longer separates the regimes'
            )

        @pytest.mark.parametrize('sos_type', [1, 2], ids=['sos1', 'sos2'])
        def test_the_written_out_solution_is_a_member_of_the_set(self, sos_type):
            """An optimum can be right while the formulation admits shapes it should not, so the pattern is checked."""
            result = sps.solve(to_spec(sos_spec(sos_type)).expand(), SOS_DATA)
            taken = result.primal('take')
            for site in SOS_SITES:
                nonzero = taken.filter((pl.col('site') == site) & (pl.col('value') > 1e-9))['size'].to_list()
                assert len(nonzero) <= sos_type, f'{site} has {len(nonzero)} nonzero members in an SOS{sos_type} set'
                if sos_type == 2 and len(nonzero) == 2:
                    assert nonzero[1] - nonzero[0] == 1, f'{site} took two members that are not consecutive'

        @pytest.mark.parametrize('sos_type', [1, 2], ids=['sos1', 'sos2'])
        def test_the_lp_file_carries_the_set_and_a_reader_agrees(self, sos_type, tmp_path):
            """The section, in index order, and read back by a solver that takes it."""
            path = sps.write(sos_spec(sos_type), SOS_DATA, tmp_path / 'model.lp')
            text = path.read_text()

            assert '\nsos\n' in text, 'the LP file dropped the set entirely'
            section = text.split('\nsos\n')[1].split('\nend')[0].strip().splitlines()
            assert section == [
                f's0: S{sos_type} :: x0:1 x1:2 x2:3 x3:4',
                f's1: S{sos_type} :: x4:1 x5:2 x6:3 x7:4',
            ], 'the section is not the sets in index order, weighted by declared position'

            gurobipy = pytest.importorskip('gurobipy', reason='no shipped solver but gurobi reads an SOS section')
            with gurobipy.Env(params={'OutputFlag': 0}) as env:
                read = gurobipy.read(str(path), env=env)
                read.optimize()
                assert read.ObjVal == pytest.approx(sos_best(sos_type)), (
                    'the written file is not the model that was built'
                )
                read.dispose()

        def test_highs_refuses_the_written_section_which_is_why_a_set_is_written_out_for_it(self, tmp_path):
            """If HiGHS grows an SOS concept this fails, and its capability descriptor should then list ``sos``."""
            path = sps.write(sos_spec(1), SOS_DATA, tmp_path / 'model.lp')
            with pytest.raises(AssertionError):
                solve_written_file(path)

    class TestWhatASetDoesToTheRestOfTheModel:
        def test_the_example_prices_on_the_curve_and_not_on_its_hull(self):
            """Each generator's cost sits on its own curve at its dispatch, above what the hull without the set costs."""
            sources = _curve_sources()
            result = sps.solve(to_spec(SOS_YAML).expand(), sources)
            assert result.is_ok

            dispatched = result.primal('p')
            cost = result.primal('op_cost')
            on_curve = 0.0
            for row, priced in zip(dispatched.iter_rows(named=True), cost.iter_rows(named=True), strict=True):
                expected = _interpolated(row['generator'], row['value'])
                assert priced['value'] == pytest.approx(expected, abs=1e-6), (
                    f'{row["generator"]} at t={row["snapshot"]} is priced off its curve'
                )
                on_curve += expected

            assert result.objective == pytest.approx(on_curve, abs=1e-6), (
                'the objective is the sum of the costs on the curves'
            )
            relaxed = sps.solve(_without_the_set(), sources)
            assert relaxed.objective < result.objective - 1e-6, (
                'the hull costs the same, so the set restricts nothing here'
            )

    class TestWhatASetMustBeAtLoad:
        @pytest.mark.parametrize(
            ('patch', 'says'),
            [
                pytest.param(
                    {'sos': {'pick': {'type': 1, 'variable': 'nope', 'along': 'size'}}},
                    "'nope' is not a declared variable",
                    id='no-variable',
                ),
                pytest.param(
                    {'sos': {'pick': {'type': 1, 'variable': 'take', 'along': 'site2'}}},
                    "undeclared dimension 'site2'",
                    id='no-dimension',
                ),
                pytest.param(
                    {
                        'sos': {
                            'pick': {'type': 1, 'variable': 'take', 'along': 'size'},
                            'again': {'variable': 'take', 'along': 'size', 'type': 2},
                        }
                    },
                    "already carries the set declared by 'again'",
                    id='two-sets-over-one-variable',
                ),
                pytest.param(
                    {
                        'variables': {'take': {'bounds': {'lower': None}}},
                        'sos': {'pick': {'type': 1, 'variable': 'take', 'along': 'size'}},
                    },
                    'has no lower bound',
                    id='open-below',
                ),
                pytest.param(
                    {'sos': {'pick': {'type': 1, 'variable': 'take', 'along': 'size', 'kind': 1}}},
                    "unknown key 'kind'",
                    id='unknown-key',
                ),
                pytest.param(
                    {'variables': {'take': {'bounds': {'upper': None}}}}, 'has no upper bound', id='open-above'
                ),
            ],
        )
        def test_a_malformed_set_is_a_load_error_naming_it(self, patch: dict, says: str) -> None:
            """Everything about a set that is decidable without data is refused at load, in words that name it."""
            with pytest.raises(sps.errors.LanguageError, match=re.escape(says)):
                sps.check(override(sos_spec(1), [patch]))


class TestRefusals:
    class TestWhatASetMustBeAtLoad:
        @pytest.mark.parametrize(
            ('patch', 'says'),
            [
                pytest.param(
                    {
                        'dimensions': {'other': {'dtype': 'str'}},
                        'sos': {'pick': {'type': 1, 'variable': 'take', 'along': 'other'}},
                    },
                    "along 'other' is not a dim of variable 'take'",
                    id='a-dimension-the-variable-does-not-carry',
                ),
                pytest.param(
                    {'sos': {'pick': {'variable': 'take', 'along': 'size', 'type': 3}}},
                    'Write type: 1 or 2',
                    id='third-order',
                ),
            ],
        )
        def test_a_malformed_set_is_a_load_error_naming_it(self, patch: dict, says: str) -> None:
            """Everything about a set that is decidable without data is refused at load, in words that name it."""
            with pytest.raises(sps.errors.LanguageError, match=re.escape(says)):
                sps.check(override(sos_spec(1), [patch]))


class TestEdgeCases:
    class TestASetOverAVariableNarrowedByAWhere:
        @pytest.mark.parametrize(('sos_type', 'objective'), [(1, 14.0), (2, 26.0)], ids=['sos1', 'sos2'])
        def test_a_set_over_a_variable_whose_where_holds_everywhere_is_the_set_without_it(
            self, sos_type: int, objective: float
        ) -> None:
            """`cap > 2 OR cap <= 2` holds at every size though neither side does, so the sets are numbered as with no `where`."""
            from tests.differential import differential

            spec = override(sos_spec(sos_type), [{'variables': {'take': {'where': 'cap > 2 OR cap <= 2'}}}])
            with differential(spec, SOS_DATA, lp=True) as run:
                assert run.result.objective == pytest.approx(objective, rel=1e-9, abs=1e-9), 'the optimum with no where'

        def test_a_sos2_set_of_one_member_restricts_nothing(self) -> None:
            """The lone member of the south's set is left alone rather than linked to a neighbour that does not exist and pinned to zero."""
            from tests.differential import differential

            spec = override(
                sos_spec(2),
                [
                    {
                        'parameters': {'live': {'dims': ['site', 'size'], 'dtype': 'bool', 'missing': False}},
                        'variables': {
                            'take': {
                                'dims': ['site', 'size'],
                                'bounds': {'lower': 0, 'upper': 'cap'},
                                'where': 'live',
                            }
                        },
                    }
                ],
            )
            live = pl.DataFrame(
                {
                    'site': ['north'] * 4 + ['south'] * 4,
                    'size': SOS_SIZES * 2,
                    'value': [True, True, True, True, True, False, False, False],
                }
            )
            with differential(spec, SOS_DATA | {'live': live}) as run:
                assert run.result.objective == pytest.approx(17.0, rel=1e-9, abs=1e-9), 'south keeps its one member'

    class TestAModelKeptAsSetsIsMixedInteger:
        @pytest.mark.parametrize('solver_name', SET_SOLVERS)
        def test_a_partial_start_on_a_model_kept_as_sets_is_a_mixed_integer_start(self, solver_name: str) -> None:
            """A set-only model is started as a mixed-integer one, so a start that leaves a column out raises no warning."""
            _installed(solver_name)
            start = {'primal': {'take': pl.DataFrame({'site': ['north'], 'size': [1], 'value': [2.0]})}}
            with warnings.catch_warnings():
                warnings.simplefilter('error', SpecsolveWarning)
                with sps.solve(WITH_A_ROW, SOS_DATA, solver_name=solver_name, start=start) as result:
                    assert result.objective == pytest.approx(sos_best(2)), (
                        "a start is a hint: the optimum is still the sets' own"
                    )

        @pytest.mark.parametrize('solver_name', SET_SOLVERS)
        def test_a_model_kept_as_sets_starts_from_an_earlier_answer(self, solver_name: str) -> None:
            """Gurobi was started as for an LP, and warned; Xpress was started from the trivial basis it read off a set."""
            _installed(solver_name)
            with (
                sps.solve(WITH_A_ROW, SOS_DATA, solver_name=solver_name, outputs={'basis'}) as earlier,
                sps.solve(WITH_A_ROW, SOS_DATA, solver_name=solver_name, start=earlier) as result,
            ):
                assert result.objective == pytest.approx(sos_best(2)), (
                    'started from its own optimum, the solve stays there'
                )
