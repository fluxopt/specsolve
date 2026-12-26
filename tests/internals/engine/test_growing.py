"""Which dimensions take a label more without a new build, and the order a loaded solver holds what was added in.

That a model with labels added is what a fresh build makes is ``tests/test_update.py``.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import specsolve as sps
from specsolve._answer import SolveStatus
from specsolve._engine.growing import growing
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
from tests.helpers import named_spec
from tests.models import BENDERS_MASTER

if TYPE_CHECKING:
    from specsolve._sinks.tables import Appended, ChangedNumbers, SinkTables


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


def _with(sources: dict[str, Any], dimension: str, label: object) -> dict[str, Any]:
    """The sources over *dimension* with *label* after the ones it has, at the numbers of the last and a tenth more."""
    last, more = sources[dimension][-1], {dimension: [*sources[dimension], label]}
    for name, table in sources.items():
        if isinstance(table, pl.DataFrame) and dimension in table.columns:
            added = table.filter(pl.col(dimension) == last).with_columns(pl.col('value') * 1.1)
            more[name] = pl.concat([table, added.with_columns(pl.lit(label, table.schema[dimension]).alias(dimension))])
    return more


class TestContract:
    class TestTheDimensionsThatGrow:
        @pytest.mark.parametrize(
            ('spec', 'can'),
            [
                pytest.param(BENDERS_MASTER.spec, ('cut', 'fcut', 'generator'), id='rows-and-columns'),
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
            assert growing(spec.program) == can, 'a label more of any other changes a number or a row there was'

    class TestWhereAGrownVariableIsPlaced:
        @pytest.mark.parametrize(('there', 'added'), [(True, True), (False, True), (False, False)])
        def test_it_is_known_to_have_a_column_at_each_label_only_where_it_has(self, there, added):
            """An entry built later finds the columns of such a variable by position."""
            spec = named_spec(
                'over_g', {'parameters': {'on': {'dims': ['g'], 'dtype': 'bool'}}, 'variables': {'x': {'where': 'on'}}}
            )
            first, more = (
                {'g': labels, 'on': pl.DataFrame({'g': labels, 'value': values})}
                for labels, values in ((['a', 'b'], [True, there]), (['a', 'b', 'c'], [True, there, added]))
            )
            with sps.build(spec, first) as model, sps.build(spec, more) as fresh:
                grown, built = (m._built.variables['x'] for m in (model.update(more), fresh))
                assert 'grown' in model.timings()['step'].to_list(), 'the label was added to the build there was'
                for name in ('start', 'height', 'dense'):
                    assert getattr(grown, name) == getattr(built, name), f'{name} is what a fresh build has'
                assert_frame_equal(grown.table.collect(), built.table.collect())


class TestEdgeCases:
    class TestTheOrderOfALoadedSolver:
        def test_every_vector_goes_to_a_solver_in_its_order_and_comes_back_in_the_models(self):
            """What a solver took in its own order is read, started and searched by the coordinates of the model."""
            given = dict(BENDERS_MASTER.sources)
            with sps.build(BENDERS_MASTER.spec, given) as model:
                solver = _Listing(model._built.tables)
                for dimension, label in (('generator', 'g3'), ('fcut', 2), ('generator', 'g4')):
                    given |= (more := _with(given, dimension, label))
                    model.update(more)
                    assert solver.keeps(model._built.tables), 'the tables grew from the loaded ones'
                    solver.push(model._built.tables)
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
