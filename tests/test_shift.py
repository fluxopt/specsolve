"""shift and sum_back over models where both lanes have to couple neighbours alike.

The small cases, an edge, a per-entity offset, a window and each refusal, are in ``frozen/shift.yaml`` and
``frozen/sum_back.yaml``.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from tests.conftest import DISPATCH_SPEC, EXAMPLES_DIR, override
from tests.differential import differential
from tests.oracle import pd

STORAGE_YAML = EXAMPLES_DIR / 'storage.yaml'
WRAP = "shift(soc, along=snapshot, offset=1, edge='wrap')"


@pytest.fixture
def storage_inputs():
    """A load that peaks above the fleet's capacity, so the battery is required and soc is coupled."""
    n_s = 48
    p_max = pd.Series({'wind': 80.0, 'gas': 70.0})
    t = np.arange(n_s)
    load = pd.Series(
        (110 + 60 * np.sin(2 * np.pi * t / 24)).round(3),  # peaks above the fleet's 150
        index=pd.RangeIndex(n_s, name='snapshot'),
    )
    return {
        'p_max': p_max,
        'cost': pd.Series({'wind': 1.0, 'gas': 40.0}),
        'load': load,
        'snapshot': pd.RangeIndex(n_s, name='snapshot'),
        'generator': pd.Index(p_max.index, name='generator'),
    }


class TestTheEdge:
    """What a shift reads where it has no neighbour: the far end, nothing, or a fill."""

    @pytest.mark.parametrize(
        ('shift', 'offset', 'edge_row', 'filled'),
        [
            pytest.param(WRAP, 1, None, False, id='wrap-closes-the-cycle'),
            pytest.param('shift(soc, along=snapshot, offset=1)', 1, 0, False, id='the-first-row-is-dropped-#289'),
            pytest.param('shift(soc, along=snapshot, offset=-1)', -1, -1, False, id='forward-drops-the-last-row-#837'),
            pytest.param(
                'shift(soc, along=snapshot, offset=-1, edge=0)', -1, -1, True, id='a-zero-edge-keeps-the-last-row-#830'
            ),
        ],
    )
    def test_the_battery_recurrence_holds_wherever_its_neighbour_exists(
        self, storage_inputs, shift, offset, edge_row, filled
    ):
        """Every built row couples soc to its neighbour, and the edge row is dropped unless wrapped or filled."""
        original = STORAGE_YAML.read_text()
        assert WRAP in original, 'examples/storage.yaml no longer spells the wrap this test rewrites'
        if edge_row is None:
            data = storage_inputs
        else:
            data = {**storage_inputs, 'load': (storage_inputs['load'] * 0.93).round(3)}
        with differential(original.replace(WRAP, shift), data, lp=True) as run:
            soc, charge, discharge = (
                run.result.to_pandas(name).set_index('snapshot')['value'].sort_index().to_numpy()
                for name in ('soc', 'charge', 'discharge')
            )
            neighbour = np.roll(soc, offset)
            built = run.model.constraints['soc_balance'].labels.values != -1
            if edge_row is None:
                assert float(run.model.solution['discharge'].max()) > 1e-3, (
                    'the battery must actually cycle for the wrapped model to be feasible'
                )
            else:
                assert built[edge_row] == filled, 'the edge row is built exactly when the edge is filled'
                neighbour[edge_row] = 0.0
            assert np.allclose((soc - neighbour - 0.9 * charge + discharge)[built], 0.0, atol=1e-6), (
                'every built row holds, and a filled edge reads zero rather than a wraparound'
            )

    def test_shift_semantics_are_positional_not_lexicographic(self, storage_inputs):
        """String labels sort t0, t1, t10, and both lanes couple the declared neighbours instead."""
        labels = pd.Index([f't{i}' for i in range(len(storage_inputs['snapshot']))], name='snapshot')
        assert list(labels.sort_values()) != list(labels), 'the fixture is only a fixture if sorted != positional'
        data = {**storage_inputs, 'load': storage_inputs['load'].set_axis(labels), 'snapshot': labels}
        original = STORAGE_YAML.read_text()
        assert 'dtype: int' in original
        with differential(original.replace('dtype: int', 'dtype: str'), data):
            pass  # agreement on the objective is the whole assertion

    def test_a_where_on_dimension_coordinates_means_the_same_on_both_lanes(self):
        """`where: "snapshot > 0"` means the same on both lanes: a ramp that skips the first snapshot."""
        n_s = 12
        spec = override(
            DISPATCH_SPEC,
            **{
                'parameters.ramp_max': {'dims': ['generator']},
                'constraints.ramp_up': {
                    'dims': ['snapshot', 'generator'],
                    'where': 'snapshot > 0',
                    'expression': 'p - shift(p, along=snapshot, offset=1) <= ramp_max',
                },
            },
        )
        data = {
            'p_max': pd.Series({'wind': 80.0, 'gas': 200.0}),
            'cost': pd.Series({'wind': 1.0, 'gas': 40.0}),
            'ramp_max': pd.Series({'wind': 100.0, 'gas': 25.0}),  # binding on gas
            'load': pd.Series(
                (np.random.default_rng(11).uniform(0.3, 0.9, n_s) * 200.0).round(3),
                index=pd.RangeIndex(n_s, name='snapshot'),
            ),
            'snapshot': pd.RangeIndex(n_s, name='snapshot'),
            'generator': ['wind', 'gas'],
        }
        with differential(spec, data) as run:
            active = int((run.model.constraints['ramp_up'].labels != -1).sum())
            assert active == (n_s - 1) * 2, (
                'the condition must bite: the first snapshot is dropped per generator, and an absent row on '
                'the linopy lane carries label -1'
            )


class TestAbsenceUnderAWindow:
    def test_an_operand_carrying_a_constant_owes_the_window_of_constants(self):
        """`x - p` puts a constant beside the variable in every lag, and each row owes the sum of its window's."""
        spec = {
            'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
            'parameters': {'p': {'dims': ['t']}},
            'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 10}}},
            'constraints': {'w': {'dims': ['t'], 'expression': 'sum_back(x - p, along=t, window=2) >= 0'}},
            'objective': {'sense': 'minimize', 'expression': 'sum(x, over=t)'},
        }
        data = {'t': [0, 1, 2, 3], 'p': pd.DataFrame({'t': [0, 1, 2, 3], 'value': [1.0, 2.0, 3.0, 4.0]})}
        with differential(spec, data) as run:
            assert run.oracle == pytest.approx(10.0), 'the optimum pays exactly the constants the windows owe'
            rows = run.model.constraints['w'].to_polars()
            rhs = sorted(rows.group_by('labels').agg(pl.col('rhs').first())['rhs'].to_list())
            assert rhs == [1.0, 3.0, 5.0, 7.0], 'each row owes its own window of constants, moved to the right'
