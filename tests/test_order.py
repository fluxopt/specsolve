"""Row order carries no meaning: the same data, with every parameter and relation table shuffled, builds the same model.

The same is matrix, bounds, costs and right-hand sides, bit for bit. A dimension's rows are its coordinate order.
"""

from __future__ import annotations

import numpy as np
import polars as pl

import specsolve as sps


class TestRowOrderCarriesNoMeaning:
    def test_the_same_numbers_in_another_row_order_keep_the_loaded_solver(self) -> None:
        """A coefficient summed over rows in another order differs in its last bit, which is no reason to load again."""
        rng = np.random.default_rng(0)
        items, periods = 2_000, 50
        spec = {
            'dimensions': {'i': {'dtype': 'int'}, 't': {'dtype': 'int', 'ordered': True}},
            'parameters': {'cost': {'dims': ['i', 't']}},
            'variables': {'x': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 1}}},
            'constraints': {'budget': {'dims': [], 'expression': 'sum(cost * x) <= 1e6'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
        }
        cost = pl.DataFrame(
            {
                'i': np.repeat(np.arange(items), periods),
                't': np.tile(np.arange(periods), items),
                'value': rng.uniform(0.0, 1e3, items * periods) * 10.0 ** rng.integers(-6, 6, items * periods),
            }
        )
        with sps.build(spec, {'i': list(range(items)), 't': list(range(periods)), 'cost': cost}) as model:
            model.solve()
            for seed in range(3):
                model.update({'cost': cost.sample(fraction=1.0, shuffle=True, seed=seed)}).solve()
            assert model.metrics().solver_instances == 1, 'the same numbers, shuffled, loaded the solver again'

    def test_a_coefficient_moved_by_one_part_in_a_billion_loads_the_solver_again(self) -> None:
        """Only a last-bit difference keeps the solver; a change the data made, however small, reaches it."""
        spec = {
            'dimensions': {'i': {'dtype': 'int'}},
            'parameters': {'cost': {'dims': ['i']}},
            'variables': {'x': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 1}}},
            'constraints': {'budget': {'dims': [], 'expression': 'sum(cost * x) <= 10'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
        }
        cost = pl.DataFrame({'i': [0, 1, 2], 'value': [3.0, 4.0, 5.0]})
        with sps.build(spec, {'i': [0, 1, 2], 'cost': cost}) as model:
            model.solve()
            model.update({'cost': cost.with_columns(pl.col('value') * (1 + 1e-9))}).solve()
            assert model.metrics().solver_instances == 2, (
                'a coefficient moved by 1e-9 relative kept a solver that holds the old one'
            )
