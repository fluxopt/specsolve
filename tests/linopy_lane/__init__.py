"""The linopy lane: a YAML spec built as a ``linopy.Model``, the differential-test oracle; nothing under ``src/`` imports it.

Both lanes accept exactly the same language, which makes the differential tests an oracle rather than a comparison of
dialects. Two pure functions, a producer and a reader; :func:`evaluate` takes ``sources`` again rather than remembering
what :func:`build` saw::

    from tests import linopy_lane as specsolve_linopy

    m = specsolve_linopy.build('spec.yaml', {...})
    m.solve(...)
    specsolve_linopy.evaluate(m, 'spec.yaml', 'co2', {...})  # a name the file declares
    specsolve_linopy.evaluate(m, 'spec.yaml', 'sum(p * rate)', {...})  # one it never did

The same spec on the other lane, which streams::

    import specsolve as sps

    with sps.solve('spec.yaml', {...}) as result:
        result.primal('p')

**Importing this module sets** ``linopy.options['semantics'] = 'v1'``, globally: linopy's ``legacy`` default fills
every absent coordinate with 0 where the relational lane drops the row, and linopy's own context manager resets every
option to its default on exit rather than to its prior value.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import TYPE_CHECKING

try:
    import linopy
    import xarray
except ModuleNotFoundError as exc:
    msg = 'The linopy lane needs linopy and xarray, which the dev group carries: pixi install'
    raise ModuleNotFoundError(msg) from exc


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

    from specsolve._inputs import Source, SpecLike

linopy.options['semantics'] = 'v1'

__all__ = ['build', 'evaluate']


def build(spec: SpecLike, sources: Mapping[str, Source]) -> linopy.Model:
    """Attach *sources* to *spec*, as :func:`specsolve.check` takes it, and build it as a ``linopy.Model``.

    Raises:
        LanguageError: A construct the language does not accept, through the same compile step as the package.
        DataError: A source that is missing, unreadable or the wrong shape, or short of a row it refuses to miss.
        OracleCannotBuildError: A construct the language accepts and this lane does not build.
    """
    with note(f'while loading {_named(spec)}'):
        program = as_program(spec)
        refuse_relations_the_lane_does_not_build(program)
        tidy, _ = attach_sources(program, sources)
        master_coords, relations = dimension_coords(program, tidy)
        dataset = load_parameters(program, tidy, master_coords)
        built = linopy.Model()
        build_model(built, program, dataset, master_coords, relations, given_rows(program, tidy, master_coords))
    return built


def evaluate(
    built: linopy.Model,
    spec: SpecLike,
    expression: str | Mapping[str, Any],
    sources: Mapping[str, Source],
) -> xarray.DataArray:
    """Evaluate *expression*, a string, a ``cases:`` mapping or a name *spec* declares, at *built*'s solution.

    The linopy half of :meth:`specsolve.types.Result.evaluate`; 0-dimensional for a variable-free scalar.

    Raises:
        LanguageError: A construct the language does not accept, or a name *spec* does not declare.
        DataError: A source that does not fit, or a divisor with no row where the expression divides.
        SpecsolveError: A compiled ``Program`` as *spec*, or a dual read where the solve left none.
    """
    with note(f'while evaluating an expression against {_named(spec)}'):
        written = as_spec(spec)
        node = expression_node(written, expression)
        program = as_program(written)
        refuse_relations_the_lane_does_not_build(program)
        tidy, _ = attach_sources(program, sources)
        master_coords, relations = dimension_coords(program, tidy)
        dataset = load_parameters(program, tidy, master_coords)
        given = given_rows(program, tidy, master_coords)
        context = EvaluationContext(dataset, master_coords, built, relations, program, solved=True, given=given)
        named = expression if isinstance(expression, str) and expression in program.expressions else 'the expression'
        check_read_divisors_cover(f"named expression '{named}'", node, context, functools.partial(_eval, node))
        value = _eval(node, context)
        return value if isinstance(value, xarray.DataArray) else xarray.DataArray(float(value))


def _named(spec: SpecLike) -> str:
    return f"YAML '{spec}'" if isinstance(spec, (str, Path)) else 'the spec passed in'
