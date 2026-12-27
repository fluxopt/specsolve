"""How a solver holds the rows and columns added to a model it has, and which updates after that load it again.

That it answers as a fresh one does is ``tests/test_update.py``.
"""

from __future__ import annotations

from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest
from mathspec import to_spec

import specsolve as sps
from specsolve._answer import SolveStatus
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
from tests.helpers import EXAMPLES_DIR, by_coordinate, named_spec

if TYPE_CHECKING:
    from collections.abc import Iterable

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


class TestContract:
    class TestTheLoadedSolverTakesThem:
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

        def test_the_most_new_coefficients_it_takes_go_to_their_own_rows_and_columns(self, solver_name):
            """A solver in another order that took the whole matrix would give each generator the amount of another."""
            spec = named_spec(
                'over_g',
                {
                    'parameters': {'least': {'dims': ['g']}},
                    'constraints': {'enough': {'dims': ['g'], 'expression': 'least * x >= 1'}},
                },
            )

            def given(labels: Iterable[int], halved: int = 0) -> dict[str, pl.DataFrame]:
                least = {f'g{i:02}': (1.0 + i % 7) / (2 if i < halved else 1) for i in labels}
                table = pl.DataFrame({'g': [*least], 'value': [*least.values()]})
                return {'g': table.select('g'), 'least': table}

            with sps.build(spec, given(range(1, 80, 2))) as model:
                model.solve(solver_name=solver_name)
                model.update(given(range(80))).solve(solver_name=solver_name)
                got = model.update(given(range(80), halved=5)).solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 1, 'five new coefficients in 80 are taken in place'
                with sps.solve(spec, given(range(80), halved=5), solver_name=solver_name) as fresh:
                    assert by_coordinate(got.primal('x')) == pytest.approx(by_coordinate(fresh.primal('x'))), (
                        'a generator with the amount of another'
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
                        assert got.objective == pytest.approx(fresh.objective), (
                            'another optimum than a fresh build reaches'
                        )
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
                    assert got.objective == pytest.approx(fresh.objective), 'another optimum than a fresh build reaches'
                assert model.metrics().solver_instances == loads, 'a coefficient the solver had loads it again'
