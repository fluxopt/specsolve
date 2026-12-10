"""Reduced costs: computed from the duals, so one sign convention on every sink.

The oracles are a finite difference in the binding bound, each sink's own reduced costs, and one optimum done by hand.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve.errors import NoSolutionError, SpecsolveError
from tests.conftest import sweep_shapes
from tests.models import (
    QUADRATIC_ROW,
    REDUCED_COST_CASES,
    REDUCED_COST_G,
    REDUCED_COST_ONLY,
    REDUCED_COST_RTOL,
    REDUCED_COST_SOURCES,
    reduced_cost_objective,
    reduced_cost_spec,
)

if TYPE_CHECKING:
    from pathlib import Path


#: A bound moved by this much stays binding on every generator in *SOURCES*,
#: and the price it is moved against does not change.
STEP = 1e-3


class TestWhatAReducedCostIs:
    @pytest.mark.parametrize(('sense', 'balance'), REDUCED_COST_CASES)
    def test_the_reduced_cost_is_what_the_objective_pays_per_unit_of_binding_bound(
        self, solver_name: str, sense: str, balance: str
    ) -> None:
        """Raise each generator's binding bound by a step, and the objective rises by the reduced cost times it."""
        model_spec = reduced_cost_spec(sense, balance)
        with sps.solve(model_spec, REDUCED_COST_SOURCES, solver_name=solver_name, outputs=REDUCED_COST_ONLY) as answer:
            base = answer.objective
            primal = answer.primal('p')['value'].to_list()
            reduced = answer.reduced_cost('p')['value'].to_list()

        floor, cap = REDUCED_COST_SOURCES['floor']['value'].to_list(), REDUCED_COST_SOURCES['cap']['value'].to_list()
        for i, (x, rc) in enumerate(zip(primal, reduced, strict=True)):
            binding = 'cap' if x == pytest.approx(cap[i]) else 'floor' if x == pytest.approx(floor[i]) else None
            if binding is None:
                assert rc == pytest.approx(0.0, abs=REDUCED_COST_RTOL), (
                    f'{REDUCED_COST_G[i]} is between its bounds, so no bound prices it'
                )
                continue
            moved = REDUCED_COST_SOURCES[binding].with_columns(
                pl.when(pl.col('g') == REDUCED_COST_G[i]).then(pl.col('value') + STEP).otherwise('value')
            )
            rate = (
                reduced_cost_objective(model_spec, {**REDUCED_COST_SOURCES, binding: moved}, solver_name) - base
            ) / STEP
            assert rc == pytest.approx(rate, rel=REDUCED_COST_RTOL, abs=REDUCED_COST_RTOL), (
                f"{REDUCED_COST_G[i]}'s {binding} moves the objective at its reduced cost"
            )

    @pytest.mark.parametrize(('sense', 'balance'), REDUCED_COST_CASES)
    def test_the_reduced_cost_does_not_depend_on_how_the_balance_is_written(self, sense: str, balance: str) -> None:
        """By hand: ``b`` is marginal at a price of 2, so ``a`` at its bound is worth 1 less and ``c`` 1 more."""
        with sps.solve(reduced_cost_spec(sense, balance), REDUCED_COST_SOURCES, outputs=REDUCED_COST_ONLY) as answer:
            assert answer.reduced_cost('p')['value'].to_list() == pytest.approx(
                [-1.0, 0.0, 1.0], abs=REDUCED_COST_RTOL
            ), 'one reduced cost per generator, in label order'

    def test_a_quadratic_row_contributes_its_gradient_weighted_by_its_dual(self) -> None:
        """``p·q >= 4`` holds both columns strictly inside their bounds, so each reduced cost is zero."""
        pytest.importorskip('gurobipy', reason='a quadratic constraint has no other solver sink')
        with sps.solve(
            *QUADRATIC_ROW.inputs, solver_name='gurobi', solver_options={'QCPDual': 1}, outputs=REDUCED_COST_ONLY
        ) as answer:
            for name in ('p', 'q'):
                assert answer.reduced_cost(name)['value'].to_list() == pytest.approx([0.0, 0.0], abs=1e-3), (
                    f'{name} is interior on both generators; 1e-3 is the barrier the QCP stops at'
                )

    def test_the_table_is_tidy_over_the_variable_dims(self) -> None:
        with sps.solve(
            reduced_cost_spec('minimize', 'sum(p, over=g) >= total'), REDUCED_COST_SOURCES, outputs=REDUCED_COST_ONLY
        ) as answer:
            table = answer.reduced_cost('p')
        assert table.columns == ['g', 'value'], 'the primal table shape: the dimensions, then the value'
        assert table['g'].to_list() == REDUCED_COST_G, 'rows come back in label order'
        assert np.isfinite(table['value'].to_numpy()).all()


class TestWhereThereIsNoneToRead:
    def test_an_integer_variable_leaves_no_reduced_cost_and_says_why(self) -> None:
        """A reduced cost is computed from the duals, so it is refused where they are, with their message."""
        integer = reduced_cost_spec('minimize', 'sum(p, over=g) >= total', domain='integer')
        with (
            sps.solve(integer, REDUCED_COST_SOURCES, outputs=REDUCED_COST_ONLY) as answer,
            pytest.raises(SpecsolveError, match='mixed-integer'),
        ):
            answer.reduced_cost('p')

    @pytest.mark.parametrize('archived', [pytest.param(False, id='live'), pytest.param(True, id='archived')])
    def test_an_integer_answer_bridged_to_xarray_gives_the_duals_reason(self, tmp_path: Path, archived: bool) -> None:
        """A bridge reads every name the output holds, and a mixed-integer answer holds none."""
        pytest.importorskip('xarray', reason='specsolve does not install xarray, and the floors environment has none')
        integer = reduced_cost_spec('minimize', 'sum(p, over=g) >= total', domain='integer')
        with sps.solve(integer, REDUCED_COST_SOURCES, outputs=REDUCED_COST_ONLY, archive=tmp_path / 'case') as answer:
            read = sps.read_archive(tmp_path / 'case') if archived else answer
            with pytest.raises(SpecsolveError, match='mixed-integer'):
                read.to_dataset(kind='reduced_cost')

    def test_an_archived_integer_answer_gives_the_duals_reason(self, tmp_path: Path) -> None:
        """The reason a mixed-integer solve has no duals is archived once, and the reduced costs read it back."""
        sps.solve(
            reduced_cost_spec('minimize', 'sum(p, over=g) >= total', domain='integer'),
            REDUCED_COST_SOURCES,
            outputs=REDUCED_COST_ONLY,
            archive=tmp_path,
        )
        assert not (tmp_path / 'answer' / 'reduced_cost').exists(), 'nothing to write where there are no duals'
        with pytest.raises(SpecsolveError, match='mixed-integer'):
            sps.read_archive(tmp_path).reduced_cost('p')

    def test_an_infeasible_solve_has_no_values_to_read(self) -> None:
        """The refusal ``primal`` gives, ahead of the one about the duals."""
        short = {**REDUCED_COST_SOURCES, 'total': pl.DataFrame({'value': [100.0]})}
        with (
            sps.solve(
                reduced_cost_spec('minimize', 'sum(p, over=g) >= total'), short, outputs=REDUCED_COST_ONLY
            ) as answer,
            pytest.raises(NoSolutionError),
        ):
            answer.reduced_cost('p')

    def test_a_variable_nothing_declares_is_a_key_error(self) -> None:
        with (
            sps.solve(
                reduced_cost_spec('minimize', 'sum(p, over=g) >= total'),
                REDUCED_COST_SOURCES,
                outputs=REDUCED_COST_ONLY,
            ) as answer,
            pytest.raises(SpecsolveError),
        ):
            answer.reduced_cost('balance')


#: Two scenarios. At a total of 5 ``b`` is marginal at a price of 2; at 9 ``b``
#: is capped and ``c`` is marginal at 3, so every generator's reduced cost moves.
SCENARIOS = {**REDUCED_COST_SOURCES, 'total': pl.DataFrame({'scenario': ['low', 'high'], 'value': [5.0, 9.0]})}
BY_HAND = {'low': [-1.0, 0.0, 1.0], 'high': [-2.0, -1.0, 0.0]}
AXIS = sps.EachLabel('scenario')
SHAPES = sweep_shapes('in-memory', 'archiving', 'archived')


class TestSweeps:
    @pytest.mark.parametrize('swept', SHAPES)
    def test_a_sweep_reads_each_slices_reduced_costs(self, tmp_path: Path, swept) -> None:
        sweep = swept(
            tmp_path,
            reduced_cost_spec('minimize', 'sum(p, over=g) >= total'),
            SCENARIOS,
            AXIS,
            outputs=REDUCED_COST_ONLY,
        )
        for (scenario,), table in sweep.reduced_cost('p').partition_by('scenario', as_dict=True).items():
            assert table['value'].to_list() == pytest.approx(BY_HAND[scenario], abs=REDUCED_COST_RTOL), (
                f'slice {scenario!r} is priced at its own marginal generator'
            )

    @pytest.mark.parametrize('swept', SHAPES)
    def test_an_integer_sweep_gives_the_duals_reason(self, tmp_path: Path, swept) -> None:
        sweep = swept(
            tmp_path,
            reduced_cost_spec('minimize', 'sum(p, over=g) >= total', domain='integer'),
            SCENARIOS,
            AXIS,
            outputs=REDUCED_COST_ONLY,
        )
        with pytest.raises(SpecsolveError, match='mixed-integer'):
            sweep.reduced_cost('p')
