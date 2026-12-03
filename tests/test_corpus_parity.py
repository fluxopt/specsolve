"""Every referenced model, built on both lanes.

``test_ports.py`` asks whether the relational lane reaches a published
optimum; this module asks whether the linopy lane builds the same model, and
whether the written LP file re-solves to it. It needs the linopy lane, where
``test_ports.py`` runs on the bare install.
"""

from __future__ import annotations

import json

import polars as pl
import pytest

from tests.conftest import PORT_REFERENCES, PORTS_DIR, port_sources, port_spec
from tests.differential import differential
from tests.models import corpus_parity_check_recorded_duals

#: The instance files the ports attach, unfiltered.
PORTS_DATA = PORTS_DIR / 'data'


#: PyPSA's secant loss mode on ``pypsa_losses``' own network — its default, where
#: the ported tangent mode is deprecated. From
#: ``examples/ports/references/pypsa/pypsa_losses.py``'s ``secant_objective``,
#: pypsa 1.2.4, under the tolerances that script records.
SECANT_OBJECTIVE = 24432.20488089685

#: The loss each lossy line settles on, ``(snapshot, line)`` in sorted order.
#: Three low-demand snapshots make the flows reach the early segments too.
SECANT_LOSSES = [
    4.319999999999999,
    1.6236570501210394,
    4.319999999999999,
    1.2607240286010466,
    4.319999999999999,
    2.034868195461712,
    0.05571402370778852,
    0.031231008229264477,
    0.3029679080268904,
    0.14940704839558197,
    1.4593292560812914,
    0.753085939715055,
]


class TestEveryReferencedModelOnBothLanes:
    def test_the_linopy_dual_check_would_notice_a_wrong_price(self) -> None:
        """A recording one step from the truth is refused."""
        name = 'monthly_budget'
        recorded = PORT_REFERENCES[name].get('duals')
        assert recorded, f'{name} is the probe because it records duals — give the probe another model'

        constraint, table = next(iter(recorded.items()))
        wrong = {**table, 'value': [v + 1.0 for v in table['value']]}
        reference = {**PORT_REFERENCES[name], 'duals': {constraint: wrong}}

        with differential(port_spec(name), port_sources(name)) as run, pytest.raises(AssertionError, match=constraint):
            corpus_parity_check_recorded_duals(name, reference, run)

    def test_the_two_loss_approximations_are_one_model(self) -> None:
        """PyPSA's other loss mode is the same rows with different numbers in them."""
        sources = dict(port_sources('pypsa_losses'))
        sources |= {
            name: pl.DataFrame(table)
            for name, table in json.loads((PORTS_DATA / 'pypsa_losses_secants.json').read_text()).items()
        }

        with differential(port_spec('pypsa_losses'), sources, lp=True) as run:
            assert run.result.objective == pytest.approx(SECANT_OBJECTIVE, rel=1e-9), (
                'the secant instance reaches the number PyPSA reaches under its own default mode'
            )
            loss = run.result.primal('loss').sort(['snapshot', 'line'])['value'].to_list()
            assert loss == pytest.approx(SECANT_LOSSES, rel=1e-9), (
                'and sits where PyPSA sits on the approximated curve, line by line'
            )
