"""Referenced models, checked against an optimum that did not come from specsolve.

The differential harness compares two lanes reading the same resolved program, so
a shared misreading passes it; this corpus is the net for that class. Each
expected objective was published with the model, produced by somebody else's
code, or reached by a hand-written formulation on another modelling stack.
``examples/ports/references/`` holds the scripts, run out of band, and
``references.json`` records what they said, so the corpus is linopy-free and
runs on the bare-install job.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl
import pytest
import yaml

import specsolve as sps
from specsolve._sinks import SOLVERS
from tests.conftest import expanded, port_spec
from tests.conftest import port_sources as sources

if TYPE_CHECKING:
    from mathspec import Spec

#: `osemosys_utopia` is over each bundled licence: 5,733 columns against
#: Gurobi's 2,000, and 10,857 rows plus columns against the 5,000 of Xpress's
#: Community licence. On an unrestricted Gurobi licence it reaches
#: 29446.862694340936, against 29446.86269434094 from highs and OSeMOSYS's own
#: 29446.86269.
OVER_THE_LICENCE = {'gurobi': {'osemosys_utopia'}, 'xpress': {'osemosys_utopia'}}


def _as_handed_to(solver_name: str, port: dict[str, Any]) -> Spec:
    """*port* with its curves written out, and its sets too for a solver with no set concept."""
    takes_sets = 'sos' in SOLVERS[solver_name].capabilities.supports
    return expanded(port['spec'], 'piecewise') if takes_sets else expanded(port['spec'])


#: A rule a port claims, and the wrong row it is claimed against: model file,
#: constraint, the expression as shipped, and the misreading.
MISREADINGS = [
    pytest.param(
        'pypsa_store',
        'energy_balance_initial',
        'e == e_initial - store_p',
        'e == e_initial * (1 - standing_loss) - store_p',
        id='pypsa_store-the-initial-level-is-not-decayed',
    ),
    pytest.param(
        'pypsa_cvar',
        'tail_definition',
        '(1 - alpha) * (tail_average - tail_start) >= sum(probability * excess, over=scenario)',
        '(tail_average - tail_start) >= sum(probability * excess, over=scenario)',
        id='pypsa_cvar-the-tail-average-is-scaled-by-the-tail-probability',
    ),
]


class TestThePortsAgainstTheirReferences:
    def test_port_reaches_the_reference_optimum(self, port: dict[str, Any], solver_name: str) -> None:
        """The objective, never the primal — ``transport_dantzig`` reaches 153.675
        at a different vertex than the source prints, so a corpus pinned to a
        solution would fail on a solver upgrade that broke nothing. ``rtol`` is per
        port because a published optimum is rounded and a solved one is not.

        On every solver: one that mis-loads the matrix, an entry's first row off by
        one or a sense inverted, still reaches *a* number, and this is what that
        number is checked against."""
        if port['name'] in OVER_THE_LICENCE.get(solver_name, ()):
            pytest.skip(f'{port["name"]} exceeds the bundled {solver_name} licence — see OVER_THE_LICENCE')
        with sps.solve(_as_handed_to(solver_name, port), sources(port['name']), solver_name=solver_name) as result:
            assert result.is_ok, f'{port["name"]} did not solve: {result.status}'
            assert result.objective == pytest.approx(port['objective'], rel=port['rtol']), (
                f'{port["name"]} disagrees with {port["provenance"]}'
            )

    def test_port_is_inside_the_language(self, port: dict[str, Any]) -> None:
        """Compiles with no data attached, so a language regression fails separately
        from a semantics one: this breaks when compiling stops accepting the model,
        the test above when it compiles and misses the number."""
        sps.check(expanded(port['spec']))

    def test_port_reaches_the_reference_duals(self, port: dict[str, Any]) -> None:
        """The shadow prices, against the same outside implementation.

        A dual vector is where two implementations disagree quietly: which side of
        the constraint the price belongs to, and what sign an inequality's carries.
        Both of ``transport_dantzig``'s constraints are inequalities pointing
        opposite ways.

        Ports with no ``duals`` block are skipped rather than passing vacuously:
        ``pypsa_unit_commitment`` is a MILP, where a dual solution is undefined and
        specsolve refuses to invent one.
        """
        expected = port.get('duals')
        if not expected:
            pytest.skip(f'{port["name"]} records no duals (a MILP has none)')

        with sps.solve(expanded(port['spec']), sources(port['name'])) as result:
            for constraint, table in expected.items():
                dims = [c for c in table if c != 'value']
                got = result.dual(constraint).sort(dims)
                want = pl.DataFrame(table).with_columns(pl.col(d).cast(got.schema[d]) for d in dims).sort(dims)

                assert got[dims].equals(want[dims]), f'{port["name"]}.{constraint}: dual is keyed differently'
                assert got['value'].to_list() == pytest.approx(want['value'].to_list(), rel=port['rtol']), (
                    f'{port["name"]}.{constraint} disagrees with {port["provenance"]}'
                )

    @pytest.mark.parametrize(('name', 'constraint', 'shipped', 'misread'), MISREADINGS)
    def test_the_instance_can_tell_the_rule_from_its_misreading(
        self, name: str, constraint: str, shipped: str, misread: str
    ) -> None:
        """The recorded optimum only guards a rule the *instance* is sensitive to.

        Solve the ported model, then solve it again with one constraint replaced by
        the misreading, and demand the two disagree. On ``pypsa_store`` with an
        ``e_initial`` of 0, both readings of the row reach 3116.36.
        """
        spec = yaml.safe_load(port_spec(name).read_text())
        assert spec['constraints'][constraint]['expression'] == shipped, (
            f'{name}.{constraint} no longer reads `{shipped}` — this probe is pinned to a row that moved'
        )
        spec['constraints'][constraint]['expression'] = misread

        with sps.solve(expanded(port_spec(name)), sources(name)) as result:
            as_shipped = result.objective
        with sps.solve(expanded(spec), sources(name)) as result:
            misreading = result.objective

        assert misreading != pytest.approx(as_shipped, rel=1e-09), (
            f'{name} reaches {as_shipped!r} whether {constraint} reads `{shipped}` or `{misread}` — '
            f'the instance cannot tell them apart, so its recorded optimum is not evidence for the rule'
        )
