"""Sinks: how a built model leaves the engine, to a solver chosen by name or a file chosen by suffix. See README.md."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from specsolve._messages import unknown_name_message
from specsolve._sinks.capabilities import CAPABILITIES, Capabilities, Refusal, required
from specsolve._sinks.gurobi import Gurobi
from specsolve._sinks.highs import Highs
from specsolve._sinks.solver import Basis, Solver, carried
from specsolve._sinks.tables import SinkTables
from specsolve._sinks.writers import write_lp_file, write_mps_file
from specsolve._sinks.xpress import Xpress
from specsolve.errors import SpecsolveError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path
    from typing import Any

    from specsolve._sinks.capabilities import Capability
    from specsolve._sinks.tables import Ints
    from specsolve._sinks.writers import Names

__all__ = ['SOLVERS', 'WRITERS', 'SinkTables', 'Solver', 'Writer', 'loaded', 'refusal', 'solver', 'writer']

#: Every solver a caller may name, by its [`name`][specsolve._sinks.solver.Solver.name]. Closed.
SOLVERS: Mapping[str, type[Solver]] = {member.name: member for member in (Highs, Gurobi, Xpress)}


@dataclass(frozen=True)
class Writer:
    """One format: how to render it, and what it can carry, which a function has nowhere to hold."""

    write: Callable[[SinkTables, Path, Names], None]
    capabilities: Capabilities


#: Every format, by suffix. Closed. LP text reaches every construct the
#: language can, though a reader may refuse a section (HiGHS's refuses two).
#: MPS has no quadratic section, so a quadratic model is refused rather than
#: written without its quadratic part.
WRITERS: Mapping[str, Writer] = {
    '.lp': Writer(write_lp_file, Capabilities(supports=frozenset(CAPABILITIES))),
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
    previous: Ints | None = None,
    columns: Ints | None = None,
    *,
    carry: bool = False,
) -> Solver:
    """The solver to run *tables* on: *current*, with the new numbers pushed, where it [`keeps`][specsolve._sinks.solver.Solver.keeps] its load.

    Where *tables* only [`extends`][specsolve._sinks.solver.Solver.extends]
    what *current* holds, *current* takes the new rows and keeps its load;
    *previous* gives each row of *tables* its row in what *current* holds, or
    ``-1``, where the rows may have moved, and *columns* each column its
    column. ``None`` reads them as the same rows or columns.

    Otherwise *current* is closed, after *name* is resolved, and it is closed
    too when the push raises. With *carry*, a new solver starts from the basis
    *current* had loaded, [`carried`][specsolve._sinks.solver.carried] onto
    *tables*, where it had one.
    """
    wanted = solver(name)
    carried_basis = None
    if current is not None:
        kept = type(current) is wanted and current.keeps(tables, solver_options)
        if kept or (type(current) is wanted and current.extends(tables, solver_options, previous)):
            try:
                current.push(tables) if kept else current.append(tables, previous)
            except BaseException:  # an interrupt part-way leaves a stale solver too, so it is closed on every exit
                current.close()
                raise
            return current
        try:
            carried_basis = _carried_basis(current, tables, previous, columns) if carry else None
        finally:
            current.close()
    loaded = wanted(tables, solver_options)
    if carried_basis is not None:
        loaded.start(carried_basis)
    return loaded


def _carried_basis(current: Solver, tables: SinkTables, rows: Ints | None, columns: Ints | None) -> Basis | None:
    """The basis *current* has loaded, laid onto *tables*, or ``None`` where it holds none or *tables* is discrete.

    A map that is ``None`` reads the index as the same, which holds only
    where the count is too.
    """
    basis = current.basis()
    if basis is None or tables.is_discrete:
        return None
    if columns is None:
        columns = _same(len(basis.columns), tables.column_count)
    if rows is None:
        rows = _same(len(basis.rows), tables.row_count)
    if columns is None or rows is None:
        return None
    return carried(basis, tables, columns, rows)


def _same(was: int, count: int) -> Ints | None:
    """Each index its own where the counts agree, or ``None``."""
    return np.arange(count, dtype=np.int64) if was == count else None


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

    *name* is a solver name or a suffix, in either case, and the refusal
    names the construct, the sink and the sinks that do take it, without
    importing one; the LP writer takes every construct, so there is always
    one. What the model needs is [`required`][] of what was built.

    Raises:
        SpecsolveError: A name belonging to neither family.
    """
    needed = required(tables)
    if (refused := _refused(name, needed)) is None:
        return None
    takers = sorted(other for other in (*SOLVERS, *WRITERS) if other != name and _refused(other, needed) is None)
    instead = f'Sinks that do take it: {", ".join(takers)}.'
    spelled = ', '.join(CAPABILITIES[c] for c in refused.capabilities)
    if refused.together:
        return (
            f'the {name!r} sink takes {spelled} separately and refuses them together, '
            f'which is a limit of that solver rather than of the model. {instead}'
        )
    way_out = (
        ' Or write the sets out: mathspec.to_spec(...).expand() states each as binaries and linking '
        'rows, which every sink takes.'
        if 'sos' in refused.capabilities
        else ''
    )
    return (
        f'the {name!r} sink cannot take {spelled}: it has no such concept, so there is '
        f'nothing to hand the model to. {instead}{way_out}'
    )


def _refused(name: str, needed: frozenset[Capability]) -> Refusal | None:
    """What of *needed* the sink called *name* refuses, or ``None``."""
    if name in SOLVERS:
        return SOLVERS[name].capabilities.refused(needed)
    if name.lower() in WRITERS:
        return WRITERS[name.lower()].capabilities.refused(needed)
    raise SpecsolveError(unknown_name_message('sink', name, (*SOLVERS, *WRITERS)))
