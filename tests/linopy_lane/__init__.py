"""The linopy lane: a spec built as a ``linopy.Model``, the differential tests' oracle; nothing under ``src/`` imports it.

Importing it sets ``linopy.options['semantics'] = 'v1'`` globally: ``legacy`` fills an absent coordinate with 0 where
the relational lane drops the row, and linopy's context manager resets an option to its default, not its prior value.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING

import linopy
import xarray

from specsolve._api import attach_sources
from specsolve._inputs import as_program, as_spec, expression_node
from tests.linopy_lane.builder import _eval, build_model, note
from tests.linopy_lane.coverage import check_read_divisors_cover
from tests.linopy_lane.loader import (
    dimension_coords,
    given_rows,
    load_parameters,
    refuse_relations_the_lane_does_not_build,
)
from tests.linopy_lane.where import EvaluationContext

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    from mathspec import program as _program

    from specsolve._inputs import Source, SpecLike

linopy.options['semantics'] = 'v1'

__all__ = ['build', 'evaluate']


def build(spec: SpecLike, sources: Mapping[str, Source]) -> linopy.Model:
    """Attach *sources* to *spec* and build it as a ``linopy.Model``, refusing as the package does.

    Raises:
        OracleCannotBuildError: A construct the language accepts and this lane does not build.
    """
    with note(f'while loading {_named(spec)}'):
        built = linopy.Model()
        build_model(_context(as_program(spec), sources, built))
    return built


def evaluate(
    built: linopy.Model,
    spec: SpecLike,
    expression: str | Mapping[str, Any],
    sources: Mapping[str, Source],
) -> xarray.DataArray:
    """Evaluate *expression*, a string, a ``cases:`` mapping or a name *spec* declares, at *built*'s solution."""
    with note(f'while evaluating an expression against {_named(spec)}'):
        written = as_spec(spec)
        node = expression_node(written, expression)
        context = _context(as_program(written), sources, built, solved=True)
        declared = isinstance(expression, str) and expression in context.program.expressions
        named = expression if declared else 'the expression'
        check_read_divisors_cover(f"named expression '{named}'", node, context, functools.partial(_eval, node))
        value = _eval(node, context)
        return value if isinstance(value, xarray.DataArray) else xarray.DataArray(float(value))


def _context(
    program: _program.Program, sources: Mapping[str, Source], built: linopy.Model, *, solved: bool = False
) -> EvaluationContext:
    """*program* with *sources* attached through the package's own step, as both verbs read them."""
    refuse_relations_the_lane_does_not_build(program)
    tidy, _ = attach_sources(program, sources)
    coords, relations = dimension_coords(program, tidy)
    dataset = load_parameters(program, tidy, coords)
    given = given_rows(program, tidy, coords)
    return EvaluationContext(dataset, coords, built, relations, program, solved=solved, given=given)


def _named(spec: SpecLike) -> str:
    return f"YAML '{spec}'" if isinstance(spec, (str, Path)) else 'the spec passed in'
