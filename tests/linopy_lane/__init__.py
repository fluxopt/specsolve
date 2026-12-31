"""The linopy lane: a YAML spec built as a ``linopy.Model``, the differential-test oracle.

A test dependency, not part of the package: linopy and xarray come with the
``dev`` group, and nothing under ``src/`` imports this.

One language, two lanes: the same file either attaches relationally and solves
through :mod:`specsolve._api`, or is constructed here as a ``linopy.Model``.
Both accept *exactly* the same language, which is what makes the differential
tests an oracle rather than a comparison of dialects.

Two functions — a producer and a reader — and both are **pure**: YAML goes in,
a model or a value comes out, and nothing is retained. :func:`evaluate` takes
``sources`` again rather than remembering what :func:`build` saw::

    from tests import linopy_lane as specsolve_linopy

    m = specsolve_linopy.build('spec.yaml', {...})
    m.solve(...)
    specsolve_linopy.evaluate(m, 'spec.yaml', 'co2', {...})  # a name the file declares
    specsolve_linopy.evaluate(m, 'spec.yaml', 'sum(p * rate)', {...})  # one it never did

The same spec on the other lane, which streams::

    import specsolve as sps

    with sps.solve('spec.yaml', {...}) as result:
        result.primal('p')

**Importing this module sets** ``linopy.options['semantics'] = 'v1'``. This
lane speaks v1 and the option is global: linopy's ``legacy`` default fills every
absent coordinate with 0, where the relational lane drops the row, so left alone the
two lanes answer the same YAML with different numbers. linopy's own context
manager cannot scope it — its ``__exit__`` resets *every* option to its default
rather than its prior value.
"""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path
from typing import TYPE_CHECKING

import linopy
import xarray

from specsolve._api import attach_sources
from specsolve._inputs import as_program, as_spec, expression_node
from specsolve._sources import as_sources
from tests.linopy_lane.builder import _eval, build_model, note
from tests.linopy_lane.coverage import check_read_divisors_cover
from tests.linopy_lane.loader import (
    dimension_coords,
    given_rows,
    load_limited_parameter,
    load_parameters,
    refuse_tables_the_lane_does_not_build,
)
from tests.linopy_lane.where import EvaluationContext, evaluate_where

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any

    import polars as pl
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
    refuse_tables_the_lane_does_not_build(program)
    tidy = attach_sources(program, as_sources(program, sources))[0]
    coords, tables = dimension_coords(program, tidy)
    dataset = load_parameters(program, tidy, coords, tables)
    given = given_rows(program, tidy, coords)
    context = EvaluationContext(dataset, coords, built, tables, program, solved=solved, given=given)
    return _limited(context, tidy)


def _limited(context: EvaluationContext, tidy: Mapping[str, pl.DataFrame]) -> EvaluationContext:
    """*context* with each parameter that has a ``where:`` loaded where it holds, and declared ``absent`` elsewhere."""
    program, given = context.program, dict(context.given)
    parameters = dict(program.parameters)
    arrays: dict[str, xarray.DataArray] = {}
    for name, p in program.parameters.items():
        if p.where is not None:
            admitted = evaluate_where(p.where, context)
            arrays[name], held = load_limited_parameter(
                program, name, tidy[name], admitted, context.master_coords, context.tables
            )
            if p.dtype != 'bool':
                given[name] = held
            parameters[name] = dataclasses.replace(p, missing='absent', where=None)
    return dataclasses.replace(
        context,
        dataset=context.dataset.assign(arrays),
        program=dataclasses.replace(program, parameters=parameters),
        given=given,
    )


def _named(spec: SpecLike) -> str:
    return f"YAML '{spec}'" if isinstance(spec, (str, Path)) else 'the spec passed in'
