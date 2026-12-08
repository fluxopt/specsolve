"""Referenced models, checked against an optimum and duals that did not come from specsolve.

The differential harness compares two lanes reading the same resolved program, so a shared misreading passes it; this
corpus is the net for that class. ``examples/ports/references/`` holds the scripts, run out of band, and
``references.json`` records what they said, so the corpus is linopy-free and runs on the bare-install job.
"""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

import specsolve as sps
from tests.conftest import expanded
from tests.conftest import port_sources as sources


class TestThePortsAgainstTheirReferences:
    def test_port_reaches_the_reference_optimum_and_duals(self, port: dict[str, Any]) -> None:
        """The objective, never the primal: ``transport_dantzig`` reaches 153.675 at another vertex than its source."""
        with sps.solve(expanded(port['spec']), sources(port['name'])) as result:
            assert result.is_ok, f'{port["name"]} did not solve: {result.status}'
            assert result.objective == pytest.approx(port['objective'], rel=port['rtol']), (
                f'{port["name"]} disagrees with {port["provenance"]}'
            )
            for constraint, table in (port.get('duals') or {}).items():
                dims = [c for c in table if c != 'value']
                got = result.dual(constraint).sort(dims)
                want = pl.DataFrame(table).with_columns(pl.col(d).cast(got.schema[d]) for d in dims).sort(dims)
                assert got[dims].equals(want[dims]), f'{port["name"]}.{constraint}: dual is keyed differently'
                assert got['value'].to_list() == pytest.approx(want['value'].to_list(), rel=port['rtol']), (
                    f'{port["name"]}.{constraint} disagrees with {port["provenance"]}'
                )
