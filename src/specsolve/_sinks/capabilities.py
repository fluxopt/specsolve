"""What a sink can ingest, separate from the solver-independent ceiling.

A sink declares what it can ingest in one [`Capabilities`][], as shipped
rather than as its library could, so a construct it cannot take is a refusal
naming both rather than a ``kError`` from inside a library. Nothing is
rewritten at the handoff.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping

    from specsolve._sinks.tables import SinkTables

#: What a model may need a sink to have.
Capability = Literal[
    'integrality', 'sos', 'quadratic_objective', 'nonconvex_quadratic_objective', 'quadratic_constraint', 'lazy_rows'
]

#: Every capability, in the order a refusal names them, as it reads in a sentence.
CAPABILITIES: Mapping[Capability, str] = {
    'integrality': 'binary or integer variables',
    'sos': 'special-ordered sets (`sos:`)',
    'quadratic_objective': 'a quadratic objective',
    'nonconvex_quadratic_objective': 'a nonconvex quadratic objective',
    'quadratic_constraint': 'a quadratic constraint',
    'lazy_rows': 'rows added during the search (`lazy=`)',
}


@dataclass(frozen=True)
class Refusal:
    """What a sink refuses of what a model needs."""

    #: In [`CAPABILITIES`][] order.
    capabilities: list[Capability]
    #: Whether the sink takes each alone and refuses only the set of them.
    together: bool


@dataclass(frozen=True)
class Capabilities:
    """The capabilities one sink takes, and the sets of them it takes separately and refuses together."""

    supports: frozenset[Capability]
    excludes: tuple[frozenset[Capability], ...] = ()

    def refused(self, needed: frozenset[Capability]) -> Refusal | None:
        """What of *needed* this sink refuses, or ``None``: the one home for what "takes" means.

        What it cannot take at all comes in [`CAPABILITIES`][] order, whatever
        order *needed* was collected in; failing that, the first set in
        ``excludes`` that *needed* holds whole.
        """
        if missing := [c for c in CAPABILITIES if c in needed and c not in self.supports]:
            return Refusal(missing, together=False)
        if pair := next((pair for pair in self.excludes if pair <= needed), None):
            return Refusal(sorted(pair), together=True)
        return None


def required(tables: SinkTables, *, lazy: bool = False) -> frozenset[Capability]:
    """What the built model in *tables* needs a sink to have, and ``lazy_rows`` where the solve is given *lazy*.

    Read off what was built: a square the data prices at zero, an integer
    variable no column is built for, or a set with no members asks for
    nothing. Convexity never appears: the coefficients' signs decide it, and
    the sink that meets a nonconvex objective at solve time names the sinks
    that take one.
    """
    built: dict[Capability, object] = {
        'integrality': tables.has_integral,
        'quadratic_objective': tables.quad.height,
        'quadratic_constraint': tables.qmatrix.height,
        'sos': tables.sos.height,
        'lazy_rows': lazy,
    }
    return frozenset(capability for capability, present in built.items() if present)
