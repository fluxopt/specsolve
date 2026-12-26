"""An update to more labels, as a cutting plane or a priced column brings: the added ones are built alone, and the solver takes them where it stands."""

from __future__ import annotations

import re
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest
from mathspec import override, to_spec

import specsolve as sps
from specsolve._answer import SolveStatus
from specsolve._engine.growing import growable_dimensions
from specsolve._engine.readback import earlier_indices
from specsolve._sinks.capabilities import Capabilities
from specsolve._sinks.solver import (
    BASIC,
    SUPERBASIC,
    Basis,
    InfeasibleSubsystemIndices,
    Loaded,
    SolutionVectors,
    Solver,
)
from specsolve.errors import DataError
from tests.helpers import EXAMPLES_DIR, named_spec, port_sources, same_build

if TYPE_CHECKING:
    from specsolve._sinks.tables import Appended, ChangedNumbers, SinkTables

#: Two families of cuts over the capacity of each generator: a cut more is a row more, a generator a column more, each before others.
MASTER = to_spec(EXAMPLES_DIR / 'benders' / 'master.yaml')

SIZES = {'cut': 3, 'fcut': 2, 'generator': 3}


def _master(**sizes: int) -> dict[str, pl.DataFrame]:
    """The sources of `MASTER` over the first so many labels of each dimension, `SIZES` where *sizes* says nothing."""
    size = SIZES | sizes
    labels = {d: pl.DataFrame({d: range(size[d])}) for d in ('cut', 'fcut')}
    labels['generator'] = pl.DataFrame({'generator': [f'g{i}' for i in range(size['generator'])]})
    c, f, g = pl.col('cut'), pl.col('fcut'), pl.col('generator').str.slice(1).cast(pl.Float64)
    return labels | {
        'invest': labels['generator'].with_columns(value=6.3 - g / 7),
        'cut_const': labels['cut'].with_columns(value=500 + 90 * c.sqrt()),
        'cut_slope': labels['cut'].join(labels['generator'], how='cross').with_columns(value=-(4 + g) * (1 + c).sqrt()),
        'fcut_const': labels['fcut'].with_columns(value=-40.0 - 3 * f),
        'fcut_slope': labels['fcut'].join(labels['generator'], how='cross').with_columns(value=-1 - 0.1 * f * g),
    }


def _added(was: dict[str, Any], now: dict[str, Any]) -> dict[str, pl.DataFrame]:
    """The tables of *now* with a row more than in *was*, each with those after the ones it had."""
    added = {}
    for name, table in now.items():
        keys = [column for column in table.columns if column != 'value'] if isinstance(table, pl.DataFrame) else []
        if keys and table.height > was[name].height:
            added[name] = pl.concat([was[name], table.join(was[name], on=keys, how='anti', maintain_order='left')])
    return added


def _grown(model: Any) -> list[str]:
    """The dimension of each time the added labels were built alone."""
    return model.timings().filter(phase='build', step='grown').get_column('entry').to_list()


def _code(number: float) -> int:
    """A basis status told off a cost or a constant, one that `seated` leaves as it is."""
    return BASIC if number > 5 else SUPERBASIC


class _Listing(Solver):
    """A library that lists the cost of each column and the constant of each row as it is handed them, and answers with the lists."""

    name = 'listing'
    requires = ()
    capabilities = Capabilities(supports=frozenset())
    unavailable_message = ''
    lp_values = MappingProxyType({'complete': 'used', 'partial': 'used'})
    recorded_options = frozenset()
    status = SolveStatus('optimal')

    def _load(self, tables: SinkTables) -> Loaded:
        self.costs = tables.dense_columns(np.inf).cost.tolist()
        self.constants = tables.dense_rows(np.inf).constant.tolist()
        return Loaded(None, lambda: None)

    def _append(self, added: Appended) -> None:
        self.costs += added.columns.cost.tolist()
        self.constants += added.rows.constant.tolist()

    def _push(self, tables: SinkTables, changed: ChangedNumbers) -> None:
        assert not changed.costs.size, 'a column that was there costs what it did'
        assert not changed.constants.size, 'a row that was there asks what it did'

    @classmethod
    def _infinity(cls) -> float:
        return float('inf')

    def _start(self, given: Any) -> None:
        self.given = given

    def _solve(self, tables: SinkTables) -> SolveStatus:
        return self.status

    def _solution(self, tables: SinkTables, *, dual: bool) -> SolutionVectors:
        constants = np.asarray(self.constants)
        return SolutionVectors(0.0, np.asarray(self.costs), constants, constants)

    def _basis(self) -> tuple[np.ndarray, np.ndarray]:
        columns, rows = (np.asarray([_code(n) for n in numbers]) for numbers in (self.costs, self.constants))
        return columns, rows

    def _dual_bound(self, tables: SinkTables) -> None:
        return None

    def _dual_ray(self) -> Any:
        return np.asarray(self.constants)

    def _infeasible_subsystem(self) -> InfeasibleSubsystemIndices:
        column = np.asarray([len(self.costs) - 1])
        return InfeasibleSubsystemIndices(np.asarray([len(self.constants) - 1]), column, column)


def _same_answer(got: Any, want: Any, names: Any) -> None:
    """Two answers to one model whose optimum is unique."""
    assert got.objective == pytest.approx(want.objective, rel=1e-7), 'another optimum'
    for name in names:
        ours, theirs = got.primal(name), want.primal(name)
        assert ours.drop('value').equals(theirs.drop('value')), f'{name} is read at other coordinates'
        assert ours['value'].to_list() == pytest.approx(theirs['value'].to_list(), abs=1e-6), f'{name} is another'


#: The sizes a master takes step by step.
GAINED = [
    pytest.param([{'cut': 4}, {'cut': 5}, {'cut': 7}], id='rows-after-all'),
    pytest.param([{'fcut': 3}, {'fcut': 5}], id='rows-before-others'),
    pytest.param([{'cut': 4, 'fcut': 3}, {'cut': 6, 'fcut': 3}], id='rows-of-two-kinds'),
    pytest.param([{'generator': 4}, {'generator': 6}], id='columns-before-another'),
    pytest.param([{'generator': 4}, {'generator': 4, 'cut': 4}, {'generator': 5, 'cut': 4}], id='columns-then-rows'),
]


class TestContract:
    class TestTheAddedLabelsAreBuiltAlone:
        @pytest.mark.parametrize('steps', GAINED)
        def test_a_grown_model_is_what_a_fresh_build_makes(self, steps):
            """Every table, every place and every diagnostic, and no entry built or read again (#2513)."""
            given = _master()
            with sps.build(MASTER, given) as model:
                since = model.timings().height
                for sizes in steps:
                    given |= (more := _added(given, _master(**sizes)))
                    with sps.build(MASTER, given) as fresh:
                        same_build(model.update(more), fresh)
                laps = model.timings().slice(since).filter(phase='build')
            assert set(laps['step']) == {'grown'}, 'an entry was built or read again'

        @pytest.mark.parametrize('name', ['cut_const', 'cut_slope', 'fcut_const', 'invest'])
        @pytest.mark.parametrize(
            'steps', [[{'cut': 4}, {'cut': 6}], [{'generator': 4}, {'generator': 5}]], ids=['rows', 'columns']
        )
        def test_new_numbers_before_and_after_growing_are_read(self, steps, name):
            """Each update of *name* follows the last, and what it learnt of the smaller model is not read in the grown one."""
            given = _master()
            with sps.build(MASTER, given) as model:

                def update(step: dict[str, pl.DataFrame]) -> None:
                    given.update(step)
                    with sps.build(MASTER, given) as fresh:
                        same_build(model.update(step), fresh)

                for sizes in steps:
                    update({name: given[name].with_columns(pl.col('value') * 1.25)})
                    update({name: given[name].with_columns(pl.col('value') * 1.25)})
                    update(_added(given, _master(**sizes)))
                update({name: given[name].with_columns(pl.col('value') * 1.25)})
                assert len(_grown(model)) == len(steps), 'new numbers bring no label'

        def test_a_cost_read_before_columns_were_added_ahead_of_its_own_is_read_again(self):
            """The columns the objective reads each have another index once the variable before them has one more."""
            spec = named_spec('cost_on_the_second_variable')
            given = {'g': ['a', 'b'], 'k': ['u', 'v'], 'd': pl.DataFrame({'k': ['u', 'v'], 'value': [1.0, 2.0]})}
            with sps.build(spec, given) as model:
                for step in (
                    {'d': given['d'].with_columns(value=pl.Series([3.0, 4.0]))},
                    {'g': ['a', 'b', 'c']},
                    {'d': given['d'].with_columns(value=pl.Series([5.0, 6.0]))},
                ):
                    given |= step
                    with sps.build(spec, given) as fresh:
                        same_build(model.update(step), fresh)
                assert _grown(model) == ['g'], 'the added column was built alone'

        @pytest.mark.parametrize(
            ('cap', 'grows'),
            [
                pytest.param(5.0, False, id='one-number'),
                pytest.param({'a': 5.0}, True, id='a-map'),
                pytest.param(pl.DataFrame({'g': ['a'], 'value': [5.0]}), True, id='a-table'),
            ],
        )
        def test_a_source_left_as_it_was_reads_the_added_label_as_a_fresh_build_does(self, cap, grows):
            """One number is read at every label there is, and a table without the added one takes what `missing:` says (#2507)."""
            spec = named_spec('missing_is_zero')
            with (
                sps.build(spec, {'g': ['a'], 'cap': cap}) as model,
                sps.build(spec, {'g': ['a', 'b'], 'cap': cap}) as fresh,
            ):
                same_build(model.update({'g': ['a', 'b']}), fresh)
                assert bool(_grown(model)) == grows, 'only a table says it has no row for the added label'

        def test_a_column_by_position_that_is_short_of_the_added_label_is_refused(self):
            """It has a value per label, so the added one is not read as missing (#2507)."""
            model = sps.build(named_spec('missing_is_zero'), {'g': ['a'], 'cap': [5.0]})
            with model, pytest.raises(DataError, match='1 values against 2'):
                model.update({'g': ['a', 'b']})

        def test_a_label_that_brings_other_numbers_for_the_ones_before_is_built_with_them(self):
            """The rows a table had come first or the whole of it is read."""
            given = _master()
            step = {
                name: table.with_columns(pl.col('value') * 1.25) if name == 'cut_const' else table
                for name, table in _added(given, _master(cut=4)).items()
            }
            with sps.build(MASTER, given) as model, sps.build(MASTER, given | step) as fresh:
                same_build(model.update(step), fresh)
                assert _grown(model) == [], 'the cuts there were changed too'

        def test_the_last_labels_of_a_ported_model_come_back(self, port):
            """Each dimension that can grow, less its last two labels and given them again one at a time."""
            spec = to_spec(port['spec']).expand()
            whole = sps.tidy(spec, port_sources(port['name']))

            def first(dimension: str, count: int) -> dict[str, pl.DataFrame]:
                kept = pl.col(dimension).is_in(whole[dimension][dimension].head(count).to_list())
                return {name: table.filter(kept) for name, table in whole.items() if dimension in table.columns}

            tried = 0
            for dimension in growable_dimensions(spec.program):
                size = whole[dimension].height
                given = whole | first(dimension, size - 2)
                try:
                    model = sps.build(spec, given)
                except sps.errors.DataError:
                    continue
                with model:
                    for count in (size - 1, size):
                        given |= (more := _added(given, first(dimension, count)))
                        with sps.build(spec, given) as fresh:
                            same_build(model.update(more), fresh)
                tried += 1
            if not tried:
                pytest.skip(f'no dimension of {port["name"]} can be built with two labels less and grow')

    class TestTheLoadedSolverTakesThem:
        @pytest.mark.parametrize('domain', ['continuous', 'integer'])
        @pytest.mark.parametrize('steps', GAINED)
        def test_a_solver_answers_the_grown_model_as_a_fresh_one_does(self, steps, domain, solver_name):
            """One solver, loaded once, whatever order it holds the rows and columns in."""
            spec, given = override(MASTER, [{'variables': {'cap': {'domain': domain}}}]), _master()
            with sps.build(spec, given) as model:
                model.solve(solver_name=solver_name)
                for sizes in steps:
                    given |= (more := _added(given, _master(**sizes)))
                    with sps.solve(spec, given, solver_name=solver_name) as fresh:
                        got = model.update(more).solve(solver_name=solver_name)
                        _same_answer(got, fresh, ['cap', 'theta'])
                        if domain == 'continuous':
                            for name in ('optimality_cut', 'feasibility_cut'):
                                ours, theirs = got.dual(name), fresh.dual(name)
                                assert ours.drop('value').equals(theirs.drop('value')), f'{name} is priced elsewhere'
                                assert ours['value'].to_list() == pytest.approx(theirs['value'].to_list(), abs=1e-6), (
                                    f'{name} has another price'
                                )
                assert model.metrics().solver_instances == 1, 'the added rows and columns went into the loaded model'

        def test_what_grows_between_two_solves_is_taken_at_once(self, solver_name):
            """Two updates of one kind of row and one of a column before the solver is asked again."""
            given = _master()
            with sps.build(MASTER, given) as model:
                model.solve(solver_name=solver_name)
                for sizes in ({'cut': 4}, {'cut': 5}, {'cut': 5, 'generator': 4}):
                    given |= (more := _added(given, _master(**sizes)))
                    model.update(more)
                with sps.solve(MASTER, given, solver_name=solver_name) as fresh:
                    _same_answer(model.solve(solver_name=solver_name), fresh, ['cap', 'theta'])
                assert model.metrics().solver_instances == 1, 'the solver takes the additions of all three'

        def test_new_numbers_reach_the_places_the_solver_put_the_rows_and_columns(self, solver_name):
            """A cost, a bound, a constant and a coefficient of a model that grew in the middle, each on the loaded solver."""
            spec = override(
                MASTER,
                [
                    {
                        'parameters': {'most': {'dims': ['generator']}},
                        'variables': {'cap': {'bounds': {'upper': 'most'}}},
                    }
                ],
            )

            def most(count: int) -> dict[str, pl.DataFrame]:
                return {'most': _master(generator=count)['generator'].with_columns(value=50.0)}

            given = _master() | most(3)
            with sps.build(spec, given) as model:
                model.solve(solver_name=solver_name)
                for now in (_master(generator=6) | most(6), _master(generator=6, fcut=5) | most(6)):
                    given |= (more := _added(given, now))
                    model.update(more).solve(solver_name=solver_name)
                last = pl.int_range(pl.len()) == pl.len() - 2
                for name in ('invest', 'most', 'fcut_const', 'fcut_slope'):
                    change = {name: given[name].with_columns(pl.col('value') * pl.when(last).then(0.4).otherwise(1.0))}
                    given |= change
                    with sps.solve(spec, given, solver_name=solver_name) as fresh:
                        _same_answer(model.update(change).solve(solver_name=solver_name), fresh, ['cap', 'theta'])
                assert model.metrics().solver_instances == 1, 'each number went into the loaded model'

        def test_every_vector_goes_to_a_solver_in_its_order_and_comes_back_in_the_models(self):
            """What a solver took in its own order is read, started and searched by the coordinates of the model."""
            given = _master()
            with sps.build(MASTER, given) as model:
                solver = _Listing(model._built.tables)
                for now in (_master(generator=5), _master(generator=5, fcut=4)):
                    given |= (more := _added(given, now))
                    earlier = partial(earlier_indices, model._built)
                    built = model.update(more)._built
                    assert solver.take(built.tables, partial(earlier, built)), 'the tables grew from the loaded ones'
                tables = model._built.tables
            costs, constants = tables.dense_columns(np.inf).cost.tolist(), tables.dense_rows(np.inf).constant.tolist()
            assert solver.costs != costs, 'the solver has the columns in another order, or the test proves nothing'
            assert solver.constants != constants, 'and the rows'

            answer = solver.run(tables, basis=True)
            assert answer.primal.to_list() == costs
            assert answer.activity.to_list() == constants
            assert answer.dual.to_list() == constants
            assert answer.basis.columns.tolist() == [_code(cost) for cost in costs]
            assert answer.basis.rows.tolist() == [_code(constant) for constant in constants]
            solver.status = SolveStatus('infeasible', has_primal=False)
            assert solver.run(tables).dual_ray.to_list() == constants

            solver.start(np.asarray(costs))
            assert solver.given.tolist() == solver.costs
            codes = (np.asarray([_code(number) for number in numbers], np.int8) for numbers in (costs, constants))
            solver.start(Basis(*codes))
            assert solver.given.columns.tolist() == [_code(cost) for cost in solver.costs]
            assert solver.given.rows.tolist() == [_code(constant) for constant in solver.constants]

            found = solver.infeasible_subsystem()
            assert [constants[row] for row in found.rows] == solver.constants[-1:], 'the row it took last'
            assert [costs[column] for column in found.lower] == solver.costs[-1:], 'the column it took last'
            assert [costs[column] for column in found.upper] == solver.costs[-1:], 'the column it took last'

        def test_the_conflict_in_a_grown_model_is_named_by_its_own_labels(self, solver_name):
            """The row and the bounds of an infeasible subsystem, once each was added before others."""
            given = _master()
            with sps.build(MASTER, given) as model:
                model.solve(solver_name=solver_name)
                given |= (more := _added(given, _master(generator=4)))
                model.update(more).solve(solver_name=solver_name)
                more = _added(given, _master(generator=4, fcut=3))
                much = pl.when(pl.col('fcut') == 2).then(-1e5).otherwise('value').alias('value')
                model.update(more | {'fcut_const': more['fcut_const'].with_columns(much)})
                assert model.solve(solver_name=solver_name).termination_condition == 'infeasible'
                found = model.infeasible_subsystem()
                assert model.metrics().solver_instances == 1, 'the solver took what was added'
            assert list(found.constraints) == ['feasibility_cut'], 'the cuts under theta hold with any capacity'
            assert found.constraints['feasibility_cut'].to_dicts() == [{'fcut': 2, 'value': -1e5}], 'the added cut'
            assert list(found.upper) == ['cap'], 'more capacity than any generator may have'
            assert found.upper['cap']['generator'].to_list() == ['g0', 'g1', 'g2', 'g3'], (
                'every generator is at its most'
            )

        @pytest.mark.parametrize(
            'steps',
            [
                pytest.param([{'fcut': 3}, {'fcut': 4}], id='a-row'),
                pytest.param([{'generator': 4}, {'generator': 5}], id='a-column'),
            ],
        )
        def test_many_new_coefficients_beside_a_label_load_the_solver_again(self, steps, solver_name):
            """A solver that would hand over the whole matrix loads the model, in its own order."""
            given = _master()
            with sps.build(MASTER, given) as model:
                model.solve(solver_name=solver_name)
                for sizes in steps:
                    given |= (more := _added(given, _master(**sizes)))
                    model.update(more).solve(solver_name=solver_name)
                    scaled = given['fcut_slope'].with_columns(pl.col('value') * 1.1)
                    given['fcut_slope'] = scaled
                    with sps.solve(MASTER, given, solver_name=solver_name) as fresh:
                        got = model.update({'fcut_slope': scaled}).solve(solver_name=solver_name)
                        _same_answer(got, fresh, ['cap', 'theta'])
                assert model.metrics().solver_instances == 3, 'one load, and one for each time every slope moved'

        @pytest.mark.parametrize(
            ('gained', 'solved', 'loads'),
            [
                pytest.param({'fcut': 4}, True, 2, id='a-row-taken'),
                pytest.param({'fcut': 4}, False, 2, id='a-row-not-yet-taken'),
                pytest.param({'generator': 5}, True, 2, id='a-column-taken'),
                pytest.param({'generator': 5}, False, 1, id='of-a-column-not-yet-taken'),
            ],
        )
        def test_a_coefficient_that_becomes_zero_after_growing_loads_the_solver_again(
            self, gained, solved, loads, solver_name
        ):
            """A solver may take the whole matrix for one, and it holds this model in another order (#2513); one it never had is not there to lose."""
            given = _master()
            with sps.build(MASTER, given) as model:
                model.solve(solver_name=solver_name)
                given |= (more := _added(given, _master(**gained)))
                model.update(more)
                if solved:
                    model.solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 1, 'the label itself is taken in place'
                last = pl.int_range(pl.len()) == pl.len() - 1
                given['cut_slope'] = given['cut_slope'].with_columns(value=pl.when(~last).then('value').otherwise(0.0))
                with sps.solve(MASTER, given, solver_name=solver_name) as fresh:
                    got = model.update({'cut_slope': given['cut_slope']}).solve(solver_name=solver_name)
                    _same_answer(got, fresh, ['cap', 'theta'])
                assert model.metrics().solver_instances == loads, 'a coefficient the solver had loads it again'

    class TestWhatIsNotBuiltAlone:
        @pytest.mark.parametrize(
            ('spec', 'can'),
            [
                pytest.param(MASTER, ('cut', 'fcut', 'generator'), id='rows-and-columns'),
                pytest.param(named_spec('over_t'), (), id='an-ordered-dimension'),
                pytest.param(named_spec('dimension_tables_units'), (), id='a-dimension-with-members-and-its-members'),
                pytest.param(named_spec('dimension_tables_two_roles'), (), id='an-ordered-dimension-with-an-alias'),
                pytest.param(
                    named_spec(
                        'over_g', {'dimensions': {'h': {'alias': 'g'}}, 'variables': {'y': {'dims': ['g', 'h']}}}
                    ),
                    (),
                    id='a-dimension-with-an-alias',
                ),
                pytest.param(
                    named_spec(
                        'over_g', {'variables': {'y': {'dims': ['g', 'k']}}, 'dimensions': {'k': {'dtype': 'str'}}}
                    ),
                    ('g',),
                    id='a-dimension-after-another',
                ),
                pytest.param(
                    named_spec(
                        'over_g',
                        {
                            'dimensions': {'k': {'dtype': 'str', 'ordered': True}},
                            'variables': {'y': {'dims': ['g', 'k'], 'bounds': {'lower': 0, 'upper': 1}}},
                            'sos': {'pick': {'variable': 'y', 'along': 'k', 'type': 1}},
                        },
                    ),
                    (),
                    id='a-spec-with-an-sos-set',
                ),
                pytest.param(
                    named_spec(
                        'over_g', {'dimensions': {'k': {'dtype': 'str'}}, 'mappings': {'g': {'kind': {'dim': 'k'}}}}
                    ),
                    ('g',),
                    id='a-dimension-another-maps-to',
                ),
                pytest.param(
                    named_spec(
                        'over_g',
                        {
                            'parameters': {'p': {'dims': ['g']}},
                            'constraints': {'c': {'dims': [], 'expression': 'sum(x, over=g) <= sum(p, over=g)'}},
                        },
                    ),
                    (),
                    id='a-sum-of-numbers-alone',
                ),
                pytest.param(
                    named_spec(
                        'over_g',
                        {'constraints': {'c': {'dims': ['g'], 'expression': 'x <= 0.5 * sum(x, over=g)'}}},
                    ),
                    (),
                    id='a-row-per-label-that-sums-them-all',
                ),
                pytest.param(
                    named_spec(
                        'over_g',
                        {
                            'parameters': {'on': {'dims': ['g'], 'dtype': 'bool'}},
                            'variables': {'y': {'dims': [], 'where': 'count(on, over=g) > 2', 'bounds': {'lower': 0}}},
                        },
                    ),
                    (),
                    id='a-condition-that-counts-them',
                ),
                pytest.param(
                    named_spec(
                        'over_g',
                        {
                            'dimensions': {'k': {'dtype': 'str'}},
                            'parameters': {
                                'on': {'dims': ['g'], 'dtype': 'bool'},
                                'p': {'dims': ['k'], 'where': 'count(on, over=g) > 2'},
                            },
                            'variables': {'y': {'dims': ['k'], 'bounds': {'lower': 0, 'upper': 'p'}}},
                        },
                    ),
                    ('k',),
                    id='a-parameter-whose-condition-counts-them',
                ),
                pytest.param(
                    named_spec(
                        'over_g',
                        {
                            'parameters': {'p': {'dims': ['g']}},
                            'assumptions': {'whole': {'holds': 'sum(p, over=g) == 1'}},
                        },
                    ),
                    (),
                    id='an-assumption-on-their-sum',
                ),
            ],
        )
        def test_a_dimension_can_grow_where_a_label_more_changes_nothing_there_was(self, spec, can):
            """The dimensions of a spec whose added labels are built alone, in the order it declares them."""
            assert growable_dimensions(spec.program) == can, (
                'a label more of any other changes a number or a row there was'
            )

        @pytest.mark.parametrize(
            ('change', 'why'),
            [
                pytest.param(lambda t: t.reverse(), 'the labels there were come in another order', id='another-order'),
                pytest.param(lambda t: t.lazy(), 'a lazy table is read once, with everything else', id='a-lazy-table'),
                pytest.param(lambda t: t.head(3), 'there is no label more', id='no-label-more'),
                pytest.param(lambda t: t.cast(pl.Int32), 'the labels are of another type', id='another-type'),
            ],
        )
        def test_other_changes_of_a_dimension_are_the_update_they_were(self, change, why):
            """Whatever else a table of labels brings builds what a fresh build does."""
            given = _master()
            more = _added(given, _master(cut=4))
            step = {name: change(table) if name == 'cut' else table for name, table in more.items()}
            if why == 'there is no label more':
                step = {'cut': step['cut']}
            with sps.build(MASTER, given) as model, sps.build(MASTER, given | step) as fresh:
                same_build(model.update(step), fresh)
                assert _grown(model) == [], why

        def test_a_row_left_out_before_stays_left_out(self):
            """A row whose slack does not exist is not built, whatever is added to the sum in it."""
            spec = named_spec('absence_scalar_slack')

            def given(count: int) -> dict[str, Any]:
                f = ['a', 'b', 'c'][:count]
                cost = pl.DataFrame({'f': f, 'value': [1.0, 2.0, 3.0][:count]})
                return {'f': f, 'cost': cost, 'budget': pl.DataFrame({'value': [900.0]})}

            now = given(3)
            with sps.build(spec, given(2)) as model, sps.build(spec, now) as fresh:
                same_build(model.update({'f': now['f'], 'cost': now['cost']}), fresh)
                assert _grown(model) == ['f'], 'the row is missing in both, so nothing stands in the way'

        def test_a_condition_that_held_for_every_label_and_not_for_the_new_one_is_read_again(self):
            """What the data decided for a whole condition is not kept past a label it does not hold for."""
            spec = named_spec(
                'over_g',
                {
                    'parameters': {'p': {'dims': ['g']}, 'q': {'dims': ['g']}},
                    'constraints': {'c': {'dims': ['g'], 'where': 'p > 0', 'expression': 'q * x >= 1'}},
                },
            )

            def over_g(*values: float) -> pl.DataFrame:
                return pl.DataFrame({'g': ['a', 'b', 'c'][: len(values)], 'value': values})

            given = {'g': ['a', 'b'], 'p': over_g(1.0, 2.0), 'q': over_g(1.0, 1.0)}
            with sps.build(spec, given) as model:
                for step in (
                    {'g': ['a', 'b', 'c'], 'p': over_g(1.0, 2.0, 0.0), 'q': over_g(1.0, 1.0, 1.0)},
                    {'q': over_g(0.0, 1.0, 1.0)},
                ):
                    given |= step
                    with sps.build(spec, given) as fresh:
                        same_build(model.update(step), fresh)

        @pytest.mark.parametrize(
            'patch',
            [
                pytest.param({}, id='objective'),
                pytest.param(
                    {
                        'constraints': {'round': {'dims': ['g'], 'expression': 'p * p + q * q <= 4'}},
                        'objective': {'expression': 'sum(p + q, over=g)'},
                    },
                    id='rows',
                ),
            ],
        )
        def test_a_quadratic_model_is_built_with_its_new_columns(self, patch):
            """No solver takes a quadratic term beside the ones it has."""
            spec = named_spec('quadratic_cost', patch)

            def given(count: int) -> dict[str, Any]:
                weight = pl.DataFrame({'g': ['a', 'b', 'c'][:count], 'value': [1.0, 2.0, 3.0][:count]})
                return {'g': weight.select('g'), 'weight': weight, 'need': pl.DataFrame({'value': [9.0]})}

            now = given(3)
            with sps.build(spec, given(2)) as model, sps.build(spec, now) as fresh:
                same_build(model.update({'g': now['g'], 'weight': now['weight']}), fresh)
                assert _grown(model) == [], 'the added labels do not stand alone in a square'

        @pytest.mark.parametrize(
            ('table', 'spoiled'),
            [
                pytest.param('cut', lambda t: pl.concat([t, t.tail(1)]), id='a-label-twice'),
                pytest.param('cut_const', lambda t: t.drop('value'), id='no-column-of-numbers'),
                pytest.param('cut_const', lambda t: t.head(-1), id='no-number'),
                pytest.param('cut_const', lambda t: t.with_columns(pl.col('cut').replace(3, 9)), id='a-stranger'),
                pytest.param(
                    'cut_const', lambda t: t.with_columns(pl.when(pl.col('cut') < 3).then('value')), id='a-null'
                ),
            ],
        )
        def test_added_labels_are_refused_in_a_fresh_builds_words(self, table, spoiled):
            """The refusal speaks of the whole model, and not of the added labels alone."""
            given = _master()
            step = _added(given, _master(cut=4))
            step[table] = spoiled(step[table])
            with pytest.raises(sps.errors.DataError) as fresh:
                sps.build(MASTER, given | step)
            with (
                sps.build(MASTER, given) as model,
                pytest.raises(sps.errors.DataError, match=f'^{re.escape(str(fresh.value))}$'),
            ):
                model.update(step)

        def test_a_label_it_had_already_is_refused_in_a_fresh_builds_words(self):
            """The added labels alone name no label twice where one was there before."""
            given = _master()
            step = {n: pl.concat([t, t.filter(cut=1)]) for n, t in given.items() if 'cut' in t.columns}
            with pytest.raises(sps.errors.DataError) as fresh:
                sps.build(MASTER, given | step)
            with (
                sps.build(MASTER, given) as model,
                pytest.raises(sps.errors.DataError, match=f'^{re.escape(str(fresh.value))}$'),
            ):
                model.update(step)

        def test_an_array_written_into_after_growing_is_read_again(self):
            """The grown tables are the model's own, so a caller may write the coordinates of a cut into the array of the last."""
            given = _master()
            more = _added(given, _master(cut=5))
            cuts = more['cut_const']['cut'].to_numpy().copy()
            more['cut_const'] = more['cut_const'].with_columns(cut=pl.Series(cuts))
            with sps.build(MASTER, given) as model:
                model.update(more)
                assert _grown(model) == ['cut'], 'the added cuts were built alone'
                cuts[3:] = [4, 3]
                model.update({'cut_const': more['cut_const']})
                with sps.build(MASTER, given | more) as fresh:
                    same_build(model, fresh)

        def test_added_labels_that_carry_a_mapping_beside_them_are_refused(self):
            """A mapping has a source of its own, and an update says so as a build does (#2507)."""

            def given(count: int) -> dict[str, Any]:
                g = pl.DataFrame({'g': ['a', 'b', 'c'][:count]})
                return {'g': g, 'g.b': g.with_columns(b=pl.lit(1)), 'p_max': g.with_columns(value=pl.lit(8.0))}

            model = sps.build(named_spec('data_parity_mapping_int'), given(2) | {'b': [1, 2]})
            more = given(3)
            with model, pytest.raises(DataError, match="carries a 'b' column"):
                model.update(more | {'g': more['g.b']})

        def test_a_mapping_written_into_before_a_label_is_added_is_read_again(self):
            """One array holds a bus per generator, and a generator moves in the update that adds another."""
            spec, buses = named_spec('data_parity_mapping_int'), np.array([1, 1, 2])

            def given(count: int) -> dict[str, Any]:
                g = ['a', 'b', 'c'][:count]
                most = pl.DataFrame({'g': g, 'value': [8.0, 9.0, 7.0][:count]})
                return {'g': g, 'g.b': pl.DataFrame({'g': g, 'b': buses[:count]}), 'p_max': most}

            with sps.build(spec, given(2) | {'b': [1, 2]}) as model:
                buses[0] = 2
                model.update(given(3))
                with sps.build(spec, given(3) | {'b': [1, 2]}) as fresh:
                    same_build(model, fresh)
