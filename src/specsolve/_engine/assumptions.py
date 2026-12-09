"""The data-time check of a model's ``assumptions:``.

A condition is read as a ``where:`` is, so it agrees with the rows that are
built. [`attach`][specsolve._engine.attaching.attach] ends with it, and
nothing else asks it, so a build, a read and the linopy lane all pass through
it there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mathspec.program import assumption_message

from specsolve._collect import collected
from specsolve._engine.conditions import narrowed
from specsolve._engine.scope import Scope
from specsolve._engine.specialize import rules_out
from specsolve._messages import coordinate_text
from specsolve._names import InternalColumn
from specsolve.errors import DataError

if TYPE_CHECKING:
    from mathspec.program import Assumption, Program

    from specsolve._attached import AttachedSources


def check_assumptions(program: Program, attached: AttachedSources) -> None:
    """Refuse *attached* data that does not hold what *program* assumes of it.

    An assumption whose ``where`` the data settles false has no coordinate to
    fail at, and is not read.

    Raises:
        DataError: An assumption the data does not hold, in the language's own
            words, with the first coordinate it fails at in dimension order.
    """
    scope = Scope(program, attached, {})
    for name, assumption in program.assumptions.items():
        if rules_out(assumption.where, attached):
            continue
        failing = _first_coordinate_it_fails_at(scope, assumption)
        if failing is not None:
            raise DataError(f'{assumption_message(name, assumption)}{failing}')


def _first_coordinate_it_fails_at(scope: Scope, assumption: Assumption) -> str | None:
    """The first coordinate the assumption does not hold at, or ``None`` where it holds everywhere.

    The failing rows arrive in whatever order the engine joined them, so they are
    sorted by position: the coordinate named is the first in dimension order on
    every build. A condition with no value at a coordinate does not hold there.
    The empty string answers a failing assumption over no dimensions. One over a
    dimension without a label has no coordinate to fail at, so it is not read.
    """
    failing = ~assumption.holds
    if assumption.where is not None:
        failing = failing & assumption.where
    dims = scope.in_dimension_order(failing.dims)
    if any(not scope.attached.dimensions[d].size for d in dims):
        return None
    in_order = narrowed(scope, dims, failing).sort([InternalColumn.POSITION_OF.of(d) for d in dims])
    offending = in_order.head(1).pipe(collected)
    if not offending.height:
        return None
    row = offending.row(0, named=True)
    at = coordinate_text({d: row[d] for d in dims})
    return f'\n  Not so at {at}' if at else ''
