"""shift over ``examples/storage.yaml``, whose battery recurrence both lanes have to couple alike.

The small cases, an edge, a per-entity offset and each refusal, are in ``frozen/shift.yaml``.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import DISPATCH_SPEC, EXAMPLES_DIR, override
from tests.differential import differential
from tests.oracle import pd

STORAGE_YAML = EXAMPLES_DIR / 'storage.yaml'


@pytest.fixture
def storage_inputs():
    """A load that peaks above the fleet's capacity, so the battery is required and soc is coupled."""
    n_s = 48
    p_max = pd.Series({'wind': 80.0, 'gas': 70.0})
    cost = pd.Series({'wind': 1.0, 'gas': 40.0})
    t = np.arange(n_s)
    load = pd.Series(
        (110 + 60 * np.sin(2 * np.pi * t / 24)).round(3),  # peaks above the fleet's 150
        index=pd.RangeIndex(n_s, name='snapshot'),
    )
    return {
        'p_max': p_max,
        'cost': cost,
        'load': load,
        'snapshot': pd.RangeIndex(n_s, name='snapshot'),
        'generator': pd.Index(p_max.index, name='generator'),
    }


def _soc_trace(result):
    """(soc, prev-contribution inputs) as plain arrays, sorted by snapshot."""
    return tuple(
        result.to_pandas(name).set_index('snapshot')['value'].sort_index().to_numpy()
        for name in ('soc', 'charge', 'discharge')
    )


def _storage_variant(replacement: str) -> str:
    """``examples/storage.yaml`` with its wrap respelled as *replacement*."""
    original = STORAGE_YAML.read_text()
    wrap = "shift(soc, along=snapshot, offset=1, edge='wrap')"
    assert wrap in original, 'examples/storage.yaml no longer spells the wrap this file rewrites'
    return original.replace(wrap, replacement)


def _dimmed(storage_inputs: dict) -> dict:
    """The storage instance with its load eased, so an acyclic battery stays feasible."""
    return {**storage_inputs, 'load': (storage_inputs['load'] * 0.93).round(3)}


RAMP_SPEC = override(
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


class TestContract:
    class TestWhatAShiftReadsWhereItHasNoPredecessor:
        """What a shift reads where it has no predecessor: nothing, the far end, or a fill."""

        def test_a_wrapping_edge_is_cyclic_on_both_lanes(self, storage_inputs):
            """`edge='wrap'` closes the recurrence, so `soc[0]` reads the last label."""
            data = storage_inputs

            with differential(STORAGE_YAML, data, lp=True) as run:
                assert float(run.model.solution['discharge'].max()) > 1e-3, (
                    'the battery must actually cycle for the model to be feasible'
                )

                soc, charge, discharge = _soc_trace(run.result)
                assert np.allclose(soc, np.roll(soc, 1) + 0.9 * charge - discharge, atol=1e-6)

        def test_shift_drops_the_row_it_has_no_predecessor_for_on_both_lanes(self, storage_inputs):
            """``soc[0]`` has no predecessor, so it is absent there and the ``t=0`` row is not built (#289)."""
            acyclic = _storage_variant('shift(soc, along=snapshot, offset=1)')
            with differential(acyclic, _dimmed(storage_inputs)) as run:
                soc, charge, discharge = _soc_trace(run.result)
                assert np.allclose(soc[1:], soc[:-1] + 0.9 * charge[1:] - discharge[1:], atol=1e-6), (
                    'the recurrence holds from the second snapshot on'
                )
                assert run.model.constraints['soc_balance'].labels.values[0] == -1, (
                    't=0 is governed by its own bounds alone, so no row is built for it'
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
            rng = np.random.default_rng(11)
            data = {
                'p_max': pd.Series({'wind': 80.0, 'gas': 200.0}),
                'cost': pd.Series({'wind': 1.0, 'gas': 40.0}),
                'ramp_max': pd.Series({'wind': 100.0, 'gas': 25.0}),  # binding on gas
                'load': pd.Series(
                    (rng.uniform(0.3, 0.9, n_s) * 200.0).round(3),
                    index=pd.RangeIndex(n_s, name='snapshot'),
                ),
            }
            data |= {'snapshot': pd.RangeIndex(n_s, name='snapshot'), 'generator': ['wind', 'gas']}

            with differential(RAMP_SPEC, data) as run:
                active = int((run.model.constraints['ramp_up'].labels != -1).sum())
                assert active == (n_s - 1) * 2, (
                    'the condition must bite: the first snapshot is dropped per generator, and an absent row on '
                    'the linopy lane carries label -1'
                )


class TestEdgeCases:
    class TestWhatAShiftReadsWhereItHasNoPredecessor:
        """What a shift reads where it has no predecessor: nothing, the far end, or a fill."""

        def test_a_forward_shift_drops_the_row_at_the_far_end_on_both_lanes(self, storage_inputs):
            """`by=-1` is the mirror of the test above: the *last* snapshot has no successor (#837)."""
            forward = _storage_variant('shift(soc, along=snapshot, offset=-1)')
            with differential(forward, _dimmed(storage_inputs)) as run:
                soc, charge, discharge = _soc_trace(run.result)
                assert np.allclose(soc[:-1], soc[1:] + 0.9 * charge[:-1] - discharge[:-1], atol=1e-6), (
                    'the recurrence reads forwards, and holds up to the second-to-last snapshot'
                )
                assert run.model.constraints['soc_balance'].labels.values[-1] == -1, (
                    'the last snapshot has no successor, so no row is built for it'
                )

        def test_a_forward_shift_with_a_zero_edge_keeps_the_far_row_on_both_lanes(self, storage_inputs):
            """`edge=0` fills what `by=-1` vacates, so the row at the far end survives (#830)."""
            filled = _storage_variant('shift(soc, along=snapshot, offset=-1, edge=0)')
            with differential(filled, _dimmed(storage_inputs)) as run:
                soc, charge, discharge = _soc_trace(run.result)
                assert run.model.constraints['soc_balance'].labels.values[-1] != -1, (
                    'edge=0 asks for a value at the boundary, so the last row is built rather than dropped'
                )
                assert np.allclose(soc[-1], 0.9 * charge[-1] - discharge[-1], atol=1e-6), (
                    'at the last snapshot the vacated successor contributes zero, not a wraparound'
                )
