"""Sinks: how a built model leaves the engine. See README.md.

A *solver* runs the sink tables and is chosen by name (``SOLVERS``); a *writer*
renders it to a file and is chosen by suffix (``WRITERS``). A solver is one
module named for it over ``solver.py``, and both writers live in
``writers.py``. Every sink reads ``tables.py``, and declares there what it
takes; neither family imports the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from specsolve._messages import unknown_name_message
from specsolve._sinks.gurobi import Gurobi
from specsolve._sinks.highs import Highs
from specsolve._sinks.solver import Solver
from specsolve._sinks.tables import Capabilities, SinkTables, required, spelled
from specsolve._sinks.writers import write_lp_file, write_mps_file
from specsolve._sinks.xpress import Xpress
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path
    from typing import Any

    from specsolve._sinks.tables import Capability
    from specsolve._sinks.writers import Names

__all__ = ['SOLVERS', 'WRITERS', 'SinkTables', 'Solver', 'Writer', 'loaded', 'refusal', 'solver', 'writer']

#: Every solver a caller may name, by its [`name`][specsolve._sinks.solver.Solver.name]. Closed.
SOLVERS: Mapping[str, type[Solver]] = {member.name: member for member in (Highs, Gurobi, Xpress)}


@dataclass(frozen=True)
class Writer:
    """One format: how to render it, and what it can carry."""

    write: Callable[[SinkTables, Path, Names], None]
    capabilities: Capabilities


#: What can be written today, by suffix. Closed. LP text reaches every
#: construct the language can, though a reader may still refuse a section
#: (HiGHS's refuses two). The MPS writer writes no quadratic section, so a
#: quadratic model is refused rather than written without its quadratic part.
WRITERS: Mapping[str, Writer] = {
    '.lp': Writer(
        write_lp_file,
        Capabilities(
            supports=frozenset(
                {'integrality', 'sos', 'quadratic_objective', 'nonconvex_quadratic_objective', 'quadratic_constraint'}
            )
        ),
    ),
    '.mps': Writer(write_mps_file, Capabilities(supports=frozenset({'integrality', 'sos'}))),
}


def solver(name: str) -> type[Solver]:
    """The solver called *name*, or why this build cannot give you it.

    Raises:
        SpecsolveError: A name outside the closed set.
        ModuleNotFoundError: A name inside it whose package this environment
            does not have.
    """
    try:
        found = SOLVERS[name]
    except KeyError:
        raise SpecsolveError(
            f'unknown solver {name!r} — this build solves with {", ".join(sorted(SOLVERS))}.'
        ) from None
    if not found.is_available():
        raise ModuleNotFoundError(
            f'{name} is a solver this build knows, but its package is not installed here. {found.unavailable_message}'
        )
    return found


def loaded(
    current: Solver | None,
    name: str,
    tables: SinkTables,
    solver_options: Mapping[str, Any] | None = None,
) -> Solver:
    """The solver to run *tables* on — *current* where it may keep what it holds.

    *current* is kept exactly when it is the named class holding a model that
    differs from this one in nothing but numbers — same
    [`structure`][specsolve._sinks.tables.SinkTables.structure], same options — and
    then the new numbers are pushed onto it. Otherwise it is closed, after
    *name* is resolved, and it is closed too when the push raises.
    """
    wanted = solver(name)
    if current is not None:
        if type(current) is wanted and current.keeps(tables, solver_options):
            try:
                current.push(tables)
            except BaseException:  # an interrupt part-way leaves a stale solver too, so it is closed on every exit
                current.close()
                raise
            return current
        current.close()
    return wanted(tables, solver_options)


def writer(suffix: str) -> Writer:
    """The writer for *suffix*.

    Raises:
        SpecsolveError: A format nothing writes; the message lists what can be.
    """
    if suffix in WRITERS:
        return WRITERS[suffix]
    raise SpecsolveError(f'unknown output format {suffix!r} — this build writes {", ".join(sorted(WRITERS))}.')


def refusal(tables: SinkTables, name: str) -> str | None:
    """The sink called *name*'s refusal of the built model in *tables*, or ``None`` where it takes it.

    *name* is a solver name or a suffix, in either case. The refusal names the
    construct, the sink, and the sinks that do take it. Answered without
    importing the sink.

    Raises:
        SpecsolveError: A name belonging to neither family.
    """
    needed = required(tables)
    if (refused := _refused(name, needed)) is None:
        return None
    takers = sorted(other for other in (*SOLVERS, *WRITERS) if other != name and _refused(other, needed) is None)
    instead = f'Sinks that do take it: {", ".join(takers)}.' if takers else 'No sink this build has takes it.'
    constructs, together = refused
    if together:
        return (
            f'the {name!r} sink takes {spelled(constructs)} separately and refuses them together, '
            f'which is a limit of that solver rather than of the model. {instead}'
        )
    way_out = (
        ' Or write the sets out: mathspec.to_spec(...).expand() states each as binaries and linking '
        'rows, which every sink takes.'
        if 'sos' in constructs
        else ''
    )
    return (
        f'the {name!r} sink cannot take {spelled(constructs)}: it has no such concept, so there is '
        f'nothing to hand the model to. {instead}{way_out}'
    )


def _refused(name: str, needed: frozenset[Capability]) -> tuple[list[Capability], bool] | None:
    """What of *needed* the sink called *name* refuses, and whether only together, or ``None``.

    The one home for what "takes" means, so a refusal and the takers it names
    cannot disagree.
    """
    if name in SOLVERS:
        table = SOLVERS[name].capabilities
    elif name.lower() in WRITERS:
        table = WRITERS[name.lower()].capabilities
    else:
        raise SpecsolveError(unknown_name_message('sink', name, (*SOLVERS, *WRITERS)))
    if missing := table.missing(needed):
        return missing, False
    if pair := table.excluded(needed):
        return sorted(pair), True
    return None
