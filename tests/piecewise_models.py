"""The curves the piecewise tests solve.

A copy of `mathspec`'s test models, since a test package is not shipped.
Watch it for drift.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from tests.fixtures import override, raw_of

NONCONVEX_YAML = (Path(__file__).parent / 'frozen' / 'models' / 'piecewise_nonconvex.yaml').read_text()
#: The same restriction said as a set; it reaches the default's optimum on every sink.
SOS2_SPEC = override(raw_of(NONCONVEX_YAML), **{'piecewise.cost_curve.method': 'sos2'})
CHP_YAML = """
dimensions:
  snapshot: {dtype: int, ordered: true}
  bp: {dtype: int, ordered: true}

parameters:
  load: {dims: [snapshot]}
  power_bp: {dims: [bp]}
  fuel_bp: {dims: [bp]}
  heat_bp: {dims: [bp]}

variables:
  power:
    dims: [snapshot]
    bounds: {lower: 0, upper: 100}
  fuel:
    dims: [snapshot]
    bounds: {lower: 0}
  heat:
    dims: [snapshot]
    bounds: {lower: 0}

piecewise:
  chp:
    along: bp
    dims: [snapshot]
    links:
      power: [power, power_bp]
      fuel: [fuel, fuel_bp]
      heat: [heat, heat_bp]

constraints:
  balance:
    dims: [snapshot]
    expression: power == load

objective:
  sense: minimize
  expression: sum(fuel, over=snapshot)
"""
GATED_YAML = """
dimensions:
  snapshot: {dtype: int, ordered: true}
  bp: {dtype: int, ordered: true}

parameters:
  load: {dims: [snapshot]}
  on_flag: {dims: [snapshot]}
  bp_x: {dims: [bp]}
  bp_y: {dims: [bp]}

variables:
  u:
    dims: [snapshot]
    domain: binary
  p:
    dims: [snapshot]
    bounds: {lower: 0, upper: 100}
  op_cost:
    dims: [snapshot]
    bounds: {lower: 0}

piecewise:
  cost_curve:
    along: bp
    dims: [snapshot]
    links:
      p: [p, bp_x]
      op_cost: [op_cost, bp_y]
    activity: u

constraints:
  commit:
    dims: [snapshot]
    expression: u == on_flag
  balance:
    dims: [snapshot]
    expression: p == load * on_flag

objective:
  sense: minimize
  expression: sum(op_cost, over=snapshot)
"""


def curve_table(points: dict) -> pl.DataFrame:
    """A per-generator curve ``{(generator, bp): value}`` as the tidy table it is supplied as."""
    return pl.DataFrame(
        {
            'generator': [g for g, _ in points],
            'bp': [k for _, k in points],
            'value': list(points.values()),
        }
    )
