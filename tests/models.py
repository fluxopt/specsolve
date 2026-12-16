"""The models tests share, each with its data and what an answer to it has to be.

A test takes a model from here, never from another test's module, and
``test_suite_layout.py`` holds the suite to that:

    with sps.solve(*MIP.inputs, solver_name='gurobi') as result: ...

A ``Model`` declared here is in ``MODELS`` by being declared, and
``test_solver_conformance.py`` runs each of them on every installed solver. A
model a sweep cuts is a spec beside the function that makes its data, since the
length of that data is what its tests vary. A model is small enough to read
here and to solve under a size-limited licence.
"""

from __future__ import annotations

import itertools
import json
import struct
import zipfile
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import polars as pl
import pytest
import yaml as pyyaml
from mathspec.program import (
    Axis,
    Constant,
    Constraint,
    Dimension,
    Mask,
    Multiply,
    Objective,
    Parameter,
    ParameterComparison,
    ParameterReference,
    Program,
    Sum,
    Variable,
    VariableReference,
)

import specsolve as sps
from specsolve.errors import SpecsolveError
from specsolve.types import Output, Result, Sweep
from tests.conftest import (
    SWEEP_SHAPES,
    schema_of,
)
from tests.fixtures import DISPATCH_SPEC, expanded, override

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Mapping
    from pathlib import Path

    from mathspec import Spec

    from tests.oracle import pd


@dataclass(frozen=True)
class Model:
    """One model, its data, and which parts of an answer to it every solver has to give.

    Attributes:
        name: The test id.
        spec: The model a solver is handed.
        sources: Its data.
        options: Solver options by solver name, where a limit or a ray needs them.
        termination: The termination conditions the model allows. A solver may
            give any of them.
        has_primal: Whether the solve leaves values.
        determined: One optimum, so the record's numbers, the primal values and
            the activity are the same on every solver.
        unique_duals: Duals and reduced costs are unique, so they are the same
            on every solver.
        constant: Each constraint's constant by row, on an infeasible model
            whose columns are bounded only by a lower bound of zero; its ray is
            the certificate ``Σ weight · constant > 0``.
        reference: The spec HiGHS answers in place of ``spec``, where HiGHS
            lacks a construct ``spec`` uses.
    """

    name: str
    spec: Mapping[str, Any]
    sources: Mapping[str, Any]
    options: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    termination: Collection[str] = ('optimal',)
    has_primal: bool = True
    determined: bool = True
    unique_duals: bool = False
    constant: Mapping[str, list[float]] | None = None
    reference: Spec | None = None

    def __str__(self) -> str:
        return self.name

    @property
    def inputs(self) -> tuple[Mapping[str, Any], dict[str, Any]]:
        """The spec and a copy of the data, as ``sps.solve`` and ``sps.build`` take them first."""
        return self.spec, dict(self.sources)


# ---------------------------------------------------------------------------
# solver options, by solver name
# ---------------------------------------------------------------------------

#: What each solver has to be asked before it will certify an infeasibility,
#: as the engine's refusal names it. HiGHS needs nothing.
CERTIFYING: dict[str, dict[str, Any]] = {'highs': {}, 'gurobi': {'InfUnbdInfo': 1}, 'xpress': {'presolve': 0}}

#: Stop at the first incumbent.
FIRST_INCUMBENT = {
    'highs': {'mip_max_improving_sols': 1},
    'gurobi': {'SolutionLimit': 1},
    'xpress': {'maxmipsol': 1},
}

#: Stop at the root node with nothing that finds a solution of its own, so any
#: incumbent a solver returns is one it was started from.
ROOT_ONLY = {
    'highs': {'mip_max_nodes': 0, 'presolve': 'off', 'mip_heuristic_effort': 0.0},
    'gurobi': {'NodeLimit': 0, 'Presolve': 0, 'Heuristics': 0, 'Cuts': 0},
    'xpress': {'maxnode': 0, 'presolve': 0, 'heuremphasis': 0, 'cutstrategy': 0},
}

#: Each member's own iteration counter — the noise-free observable of warmth.
SIMPLEX_ITERATIONS = {
    'highs': lambda solver: int(solver.handle.getInfo().simplex_iteration_count),
    'gurobi': lambda solver: int(solver.handle.IterCount),
    'xpress': lambda solver: int(solver.handle.attributes.simplexiter),
}


# ---------------------------------------------------------------------------
# continuous
# ---------------------------------------------------------------------------

LP = Model(
    'lp',
    {
        'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
        'parameters': {'load': {'dims': ['t']}, 'price': {'dims': ['t']}},
        'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 100}}},
        'constraints': {'meet': {'dims': ['t'], 'expression': 'p >= load'}},
        'objective': {'sense': 'minimize', 'expression': 'sum(p * price, over=t)'},
    },
    {
        't': [0, 1, 2],
        'load': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 2.0, 3.0]}),
        'price': pl.DataFrame({'t': [0, 1, 2], 'value': [10.0, 20.0, 30.0]}),
    },
    unique_duals=True,
)

#: Maximisation and an objective constant, the two things a solver is told outside the tables.
MAX = Model(
    'maximisation_and_constant',
    {
        'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
        'parameters': {'cap': {'dims': ['t']}},
        'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {'lim': {'dims': ['t'], 'expression': 'p <= cap'}},
        'objective': {'sense': 'maximize', 'expression': 'sum(p, over=t) + 5'},
    },
    {'t': [0, 1], 'cap': pl.DataFrame({'t': [0, 1], 'value': [3.0, 4.0]})},
    unique_duals=True,
)

#: A convex quadratic objective, with a linear term beside the quadratic one:
#: a handoff that passed only ``Q`` drops it.
QP = Model(
    'quadratic_objective',
    {
        'dimensions': {'g': {'dtype': 'str'}},
        'parameters': {'need': {'dims': []}, 'toll': {'dims': ['g']}},
        'variables': {
            'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
            'q': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
        },
        'constraints': {'meet': {'dims': [], 'expression': 'sum(p, over=g) + sum(q, over=g) >= need'}},
        'objective': {'sense': 'minimize', 'expression': 'sum(p * p + p * q + q * q + q * toll, over=g)'},
    },
    {
        'g': ['a', 'b'],
        'need': pl.DataFrame({'value': [24.0]}),
        'toll': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 7.0]}),
    },
    unique_duals=True,
)

#: Bounds and an objective, and not one row: Xpress raises on reading the
#: slacks or the duals of such a problem rather than returning empty vectors.
NO_ROWS = Model(
    'no_rows',
    {
        'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
        'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 10}}},
        'objective': {'sense': 'maximize', 'expression': 'sum(p, over=t)'},
    },
    {'t': [0, 1]},
    unique_duals=True,
)

#: A vertex worked out by hand, on which every basis status but ``superbasic``
#: appears: a column strictly inside its bounds, one at a bound, one whose
#: bounds are equal, and a row binding from each side next to one that is loose.
VERTEX = Model(
    'every_basis_status',
    {
        'variables': {
            'x': {'dims': [], 'bounds': {'lower': 0, 'upper': 10}},
            'y': {'dims': [], 'bounds': {'lower': 0, 'upper': 10}},
            'z': {'dims': [], 'bounds': {'lower': 3, 'upper': 3}},
            'w': {'dims': [], 'bounds': {'lower': -10, 'upper': 10}},
            'u': {'dims': [], 'bounds': {'lower': 0, 'upper': 2}},
        },
        'constraints': {
            'cap': {'dims': [], 'expression': 'x + y <= 4'},
            'floor': {'dims': [], 'expression': 'x - y >= 1'},
            'fixed': {'dims': [], 'expression': 'w + z == 5'},
            'loose': {'dims': [], 'expression': 'x <= 100'},
        },
        'objective': {'sense': 'maximize', 'expression': 'x + 2*y + w + u'},
    },
    {},
)

#: Two generators, two variables over them, one row tying them together. Small
#: enough that the optimum is arithmetic: the quadratic cost spreads output
#: evenly where a linear one would fill the cheapest first.
QUADRATIC_COST = Model(
    'quadratic_cost',
    {
        'dimensions': {'g': {'dtype': 'str'}},
        'parameters': {'need': {'dims': []}, 'weight': {'dims': ['g']}},
        'variables': {
            'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
            'q': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
        },
        'constraints': {'meet': {'dims': [], 'expression': 'sum(p, over=g) + sum(q, over=g) >= need'}},
        'objective': {'sense': 'minimize', 'expression': 'sum(p * p, over=g)'},
    },
    {
        'g': ['a', 'b'],
        'need': pl.DataFrame({'value': [4.0]}),
        'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 3.0]}),
    },
    determined=False,
)

#: ``p·q >= floor`` per generator, with a linear cap over the pair. Four
#: columns, so it runs under the bundled licence — and the optimum is
#: arithmetic: at the bound ``p = q = 2`` on each generator.
QUADRATIC_ROW = Model(
    'quadratic_row',
    {
        'dimensions': {'g': {'dtype': 'str'}},
        'parameters': {'floor': {'dims': []}},
        'variables': {
            'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
            'q': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
        },
        'constraints': {
            'cap': {'dims': [], 'expression': 'sum(p, over=g) <= 9'},
            'coupled': {'dims': ['g'], 'expression': 'p * q >= floor'},
        },
        'objective': {'sense': 'minimize', 'expression': 'sum(p + q, over=g)'},
    },
    {'g': ['a', 'b'], 'floor': pl.DataFrame({'value': [4.0]})},
)


BUSY_SNAPSHOTS = list(range(40))
BUSY_GENERATORS = [f'g{i}' for i in range(6)]
_BUSY_SPEC = {
    'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'generator': {'dtype': 'str'}},
    'parameters': {
        'p_max': {'dims': ['generator']},
        'cost': {'dims': ['snapshot', 'generator']},
        'load': {'dims': ['snapshot']},
    },
    'variables': {'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
    'constraints': {'balance': {'dims': ['snapshot'], 'expression': 'sum(p, over=generator) == load'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost)'},
}


def busy_sources(
    snapshots: list[int] = BUSY_SNAPSHOTS, generators: list[str] = BUSY_GENERATORS
) -> dict[str, pl.DataFrame]:
    """Deterministic data whose per-snapshot costs keep the simplex busy."""
    rng = np.random.default_rng(7)
    return {
        'snapshot': snapshots,
        'generator': generators,
        'p_max': pl.DataFrame({'generator': generators, 'value': rng.uniform(50.0, 150.0, len(generators))}),
        'cost': pl.DataFrame(
            {
                'snapshot': [s for s in snapshots for _ in generators],
                'generator': generators * len(snapshots),
                'value': rng.uniform(1.0, 50.0, len(snapshots) * len(generators)),
            }
        ),
        'load': pl.DataFrame({'snapshot': snapshots, 'value': rng.uniform(60.0, 250.0, len(snapshots))}),
    }


#: An LP big enough to make the simplex work: forty snapshots of six generators.
BUSY_DISPATCH = Model('busy_dispatch', _BUSY_SPEC, busy_sources())

#: The same columns under more rows — what makes the row-span refusal its own
#: case rather than the column refusal arriving first.
BUSY_DISPATCH_CAPPED = Model(
    'busy_dispatch_capped',
    {
        **_BUSY_SPEC,
        'parameters': {**_BUSY_SPEC['parameters'], 'cap': {'dims': ['generator']}},
        'constraints': {
            **_BUSY_SPEC['constraints'],
            'capped': {'dims': ['generator'], 'expression': 'sum(p, over=snapshot) <= cap'},
        },
    },
    busy_sources() | {'cap': pl.DataFrame({'generator': BUSY_GENERATORS, 'value': [4000.0] * len(BUSY_GENERATORS)})},
)


# ---------------------------------------------------------------------------
# discrete
# ---------------------------------------------------------------------------

MIP = Model(
    'mip',
    {
        'dimensions': {'i': {'dtype': 'int'}, 'one': {'dtype': 'int'}},
        'parameters': {'w': {'dims': ['i']}, 'cap': {'dims': ['one']}},
        'variables': {'x': {'dims': ['i'], 'domain': 'binary'}},
        'constraints': {'budget': {'dims': ['one'], 'expression': 'sum(x * w, over=i) <= cap'}},
        'objective': {'sense': 'maximize', 'expression': 'sum(x * w, over=i)'},
    },
    {
        'i': [0, 1, 2],
        'one': [0],
        'w': pl.DataFrame({'i': [0, 1, 2], 'value': [2.0, 3.0, 4.0]}),
        'cap': pl.DataFrame({'one': [0], 'value': [5.0]}),
    },
)

#: Two integer columns, their bounds, an objective, and not one row.
INTEGER_NO_ROWS = Model(
    'integer_no_rows',
    NO_ROWS.spec | {'variables': {'p': {**NO_ROWS.spec['variables']['p'], 'domain': 'integer'}}},
    NO_ROWS.sources,
)

ITEMS = [f'item{i}' for i in range(12)]


def knapsack_sources(items: list[str] = ITEMS) -> dict[str, pl.DataFrame]:
    return {
        'item': pl.DataFrame({'item': items}),
        'worth': pl.DataFrame({'item': items, 'value': [float(7 * i % 13 + 1) for i in range(len(items))]}),
        'weight': pl.DataFrame({'item': items, 'value': [float(5 * i % 11 + 1) for i in range(len(items))]}),
        'capacity': pl.DataFrame({'value': [20.0]}),
    }


#: A knapsack: the discrete model the update, start and warm-start tests share.
KNAPSACK = Model(
    'knapsack',
    {
        'dimensions': {'item': {'dtype': 'str'}},
        'parameters': {'worth': {'dims': ['item']}, 'weight': {'dims': ['item']}, 'capacity': {'dims': []}},
        'variables': {'take': {'dims': ['item'], 'domain': 'binary'}},
        'constraints': {'fits': {'dims': [], 'expression': 'sum(weight * take, over=item) <= capacity'}},
        'objective': {'sense': 'maximize', 'expression': 'sum(take * worth)'},
    },
    knapsack_sources(),
)

_MANY = [f'item{i}' for i in range(40)]

#: Forty items whose relaxation is fractional, so a search stopped early has
#: proved nothing.
HARD_KNAPSACK = {
    'item': pl.DataFrame({'item': _MANY}),
    'worth': pl.DataFrame({'item': _MANY, 'value': [float(37 * i % 101 + 50) for i in range(len(_MANY))]}),
    'weight': pl.DataFrame({'item': _MANY, 'value': [float(53 * i % 97 + 40) for i in range(len(_MANY))]}),
    'capacity': pl.DataFrame({'value': [1000.5]}),
}

LIMIT_AFTER_A_SOLUTION = Model(
    'limit_after_a_solution',
    KNAPSACK.spec,
    HARD_KNAPSACK,
    options=FIRST_INCUMBENT,
    termination=('terminated_by_limit',),
    determined=False,
)

LIMIT_BEFORE_A_SOLUTION = Model(
    'limit_before_a_solution',
    KNAPSACK.spec,
    HARD_KNAPSACK,
    options=ROOT_ONLY,
    termination=('terminated_by_limit',),
    has_primal=False,
    determined=False,
)

#: Unit commitment: binary ``u`` with ``p <= p_max * u`` and a fixed cost of committing.
#: Its data is ``conftest.commitment_inputs``, which is pandas and so a fixture.
COMMITMENT_YAML = """
dimensions:
  snapshot: {dtype: int, ordered: true}
  generator: {dtype: str}

parameters:
  p_max: {dims: [generator]}
  cost: {dims: [generator]}
  fix_cost: {dims: [generator]}
  load: {dims: [snapshot]}

variables:
  u:
    dims: [snapshot, generator]
    domain: binary
  p:
    dims: [snapshot, generator]
    bounds: {lower: 0, upper: p_max}

constraints:
  commitment:
    dims: [snapshot, generator]
    expression: p <= p_max * u
  balance:
    dims: [snapshot]
    expression: sum(p, over=generator) == load

objective:
  sense: minimize
  expression: sum(p * cost) + sum(u * fix_cost)
"""


# ---------------------------------------------------------------------------
# special-ordered sets: two sites choose among four sizes
# ---------------------------------------------------------------------------

SOS_SITES = ['north', 'south']
SOS_SIZES = [0, 1, 2, 3]

#: Value per unit and how much of it there is, by ``(site, size)``. Chosen so
#: the three regimes separate: unrestricted takes everything (39), SOS2 takes
#: an adjacent pair (26), SOS1 takes one member (14).
SOS_VALUE = {
    ('north', 0): 1.0, ('north', 1): 3.0, ('north', 2): 2.0, ('north', 3): 2.5,
    ('south', 0): 5.0, ('south', 1): 1.0, ('south', 2): 4.0, ('south', 3): 0.5,
}  # fmt: skip
SOS_CAP = {
    ('north', 0): 4.0, ('north', 1): 2.0, ('north', 2): 3.0, ('north', 3): 1.0,
    ('south', 0): 1.0, ('south', 1): 6.0, ('south', 2): 2.0, ('south', 3): 3.0,
}  # fmt: skip


def by_site_and_size(values: dict[tuple[str, int], float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            'site': [site for site, _ in values],
            'size': [size for _, size in values],
            'value': list(values.values()),
        }
    )


SOS_DATA = {
    'site': SOS_SITES,
    'size': SOS_SIZES,
    'value': by_site_and_size(SOS_VALUE),
    'cap': by_site_and_size(SOS_CAP),
}

SOS_BASE: dict[str, Any] = {
    'dimensions': {'site': {'dtype': 'str'}, 'size': {'dtype': 'int', 'ordered': True}},
    'parameters': {'value': {'dims': ['site', 'size']}, 'cap': {'dims': ['site', 'size']}},
    'variables': {'take': {'dims': ['site', 'size'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'objective': {'sense': 'maximize', 'expression': 'sum(sum(take * value, over=site), over=size)'},
}


def sos_spec(sos_type: int) -> dict[str, Any]:
    """The base model with one set over ``take``'s ``size`` dimension."""
    return SOS_BASE | {'sos': {'pick': {'variable': 'take', 'along': 'size', 'type': sos_type}}}


def sos_best(sos_type: int | None, sizes: list[int] = SOS_SIZES) -> float:
    """The optimum by enumeration — the oracle neither lane can be.

    Every set is independent (nothing couples the sites), and a set admits a
    known family of nonzero patterns: any single member for SOS1, plus any
    consecutive pair for SOS2. Taking each admitted member at its cap is
    optimal because every value is positive.
    """
    if sos_type is None:
        patterns = [tuple(sizes)]
    else:
        patterns = [(size,) for size in sizes]
        if sos_type == 2:
            patterns += list(itertools.pairwise(sizes))
    return sum(
        max(sum(SOS_VALUE[site, size] * SOS_CAP[site, size] for size in pattern) for pattern in patterns)
        for site in SOS_SITES
    )


SOS2_NO_ROWS = Model('sos2_no_rows', sos_spec(2), SOS_DATA, reference=expanded(sos_spec(2)))

_SOS2_AND_A_ROW = sos_spec(2) | {'constraints': {'total': {'dims': [], 'expression': 'sum(take) <= 100'}}}

#: The sets beside one row that does not bind.
SOS2 = Model('sos2', _SOS2_AND_A_ROW, SOS_DATA, reference=expanded(_SOS2_AND_A_ROW))


# ---------------------------------------------------------------------------
# no optimum
# ---------------------------------------------------------------------------

#: ``p`` is capped below a load it has to equal.
INFEASIBLE = Model(
    'infeasible_by_a_bound',
    {
        'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
        'parameters': {'load': {'dims': ['t']}},
        'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 1}}},
        'constraints': {'meet': {'dims': ['t'], 'expression': 'p == load'}},
        'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
    },
    {'t': [0], 'load': pl.DataFrame({'t': [0], 'value': [99.0]})},
    termination=('infeasible',),
    has_primal=False,
)

SHORT_NEED = [3.0, 0.0]
SHORT_CAP = [1.0, 5.0]

#: Two rows that cannot both hold, and no bound in the argument: ``p`` is bounded
#: only by a lower bound of zero, which delivers nothing into the combination,
#: so the certificate is the simple ``Σ weight * constant > 0``.
SHORT = Model(
    'infeasible_lp',
    {
        'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}},
        'parameters': {'need': {'dims': ['snapshot']}, 'cap': {'dims': ['snapshot']}},
        'variables': {'p': {'dims': ['snapshot'], 'bounds': {'lower': 0}}},
        'constraints': {
            'demand': {'dims': ['snapshot'], 'expression': 'p >= need'},
            'limit': {'dims': ['snapshot'], 'expression': 'p <= cap'},
        },
        'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
    },
    {
        'snapshot': pl.DataFrame({'snapshot': [0, 1]}),
        'need': pl.DataFrame({'snapshot': [0, 1], 'value': SHORT_NEED}),
        'cap': pl.DataFrame({'snapshot': [0, 1], 'value': SHORT_CAP}),
    },
    options=CERTIFYING,
    termination=('infeasible',),
    has_primal=False,
    constant={'demand': SHORT_NEED, 'limit': SHORT_CAP},
)

#: The knapsack of ``MIP`` asked to weigh more than its capacity allows.
INFEASIBLE_MIP = Model(
    'infeasible_mip',
    MIP.spec
    | {
        'constraints': {
            **MIP.spec['constraints'],
            'floor': {'dims': ['one'], 'expression': 'sum(x * w, over=i) >= cap + 1'},
        }
    },
    MIP.sources,
    termination=('infeasible',),
    has_primal=False,
)

#: ``p`` has no upper bound and the objective rewards it. A presolve that
#: meets the unbounded ray before it has a feasible point cannot tell
#: unbounded from infeasible, and Gurobi's stops there.
UNBOUNDED = Model(
    'unbounded',
    {
        'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
        'parameters': {'load': {'dims': ['t']}},
        'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0}}},
        'constraints': {'meet': {'dims': ['t'], 'expression': 'p >= load'}},
        'objective': {'sense': 'maximize', 'expression': 'sum(p, over=t)'},
    },
    {'t': [0], 'load': pl.DataFrame({'t': [0], 'value': [1.0]})},
    termination=('unbounded', 'infeasible_or_unbounded'),
    has_primal=False,
)


# ---------------------------------------------------------------------------
# swept: what a sweep cuts along a scenario or a window
# ---------------------------------------------------------------------------

SWEEP_GENERATORS = ['wind', 'gas']

#: What no slice of a sweep changes.
STATIC = {
    'generator': pl.DataFrame({'generator': SWEEP_GENERATORS}),
    'p_max': pl.DataFrame({'generator': SWEEP_GENERATORS, 'value': [10.0, 100.0]}),
    'cost': pl.DataFrame({'generator': SWEEP_GENERATORS, 'value': [1.0, 50.0]}),
}

#: The dispatch model at one load, which wind serves alone and below its capacity, so no solver has a second basis to end on.
DISPATCH = Model(
    'dispatch',
    DISPATCH_SPEC,
    {
        **STATIC,
        'snapshot': pl.DataFrame({'snapshot': range(4)}),
        'load': pl.DataFrame({'snapshot': range(4), 'value': [5.0, 6.0, 7.0, 8.0]}),
    },
    unique_duals=True,
)


def scenario_sources() -> dict[str, object]:
    """Three scenarios differing only in load — `load` carries the slice key."""
    rows = []
    for scenario, scale in (('low', 1.0), ('mid', 2.0), ('high', 3.0)):
        rows += [{'scenario': scenario, 'snapshot': t, 'value': 5.0 * scale + t} for t in range(4)]
    return {**STATIC, 'snapshot': pl.DataFrame({'snapshot': range(4)}), 'load': pl.DataFrame(rows)}


def span_sources(periods: int = 12) -> dict[str, object]:
    """A load profile of any length — the pattern repeats past twelve."""
    load = [5.0, 9.0, 30.0, 40.0, 6.0, 8.0, 35.0, 45.0, 7.0, 10.0, 25.0, 50.0]
    return {
        **STATIC,
        'snapshot': range(periods),
        'load': pl.DataFrame({'snapshot': range(periods), 'value': [load[t % len(load)] for t in range(periods)]}),
        'soc_initial': pl.DataFrame({'value': [0.0]}),
    }


def charging_at_each_horizon_end() -> dict[str, object]:
    """`span_sources` with a low load at rows 2, 5 and 8, so under a horizon of three the store is charging, not empty, where a window hands its state on."""
    load = [5.0, 9.0, 8.0, 40.0, 6.0, 8.0, 35.0, 45.0, 7.0, 10.0, 25.0, 50.0]
    return span_sources(12) | {'load': pl.DataFrame({'snapshot': range(12), 'value': load})}


#: Storage over a window's *own* labels, with the initial condition split out by a `where` on a dimension
#: literal. `soc_step` carries no `edge=`, so its vacated row drops and the
#: narrowed `soc_open` supplies it from a carried parameter.
WINDOW = {
    'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'generator': {'dtype': 'str'}},
    'parameters': {
        'p_max': {'dims': ['generator']},
        'cost': {'dims': ['generator']},
        'load': {'dims': ['snapshot']},
        'soc_initial': {'dims': []},
    },
    'variables': {
        'p': {'dims': ['snapshot', 'generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}},
        'charge': {'dims': ['snapshot'], 'bounds': {'lower': 0, 'upper': 30}},
        'discharge': {'dims': ['snapshot'], 'bounds': {'lower': 0, 'upper': 30}},
        'soc': {'dims': ['snapshot'], 'bounds': {'lower': 0, 'upper': 100}},
    },
    'constraints': {
        'balance': {
            'dims': ['snapshot'],
            'expression': 'sum(p, over=generator) + discharge - charge == load',
        },
        'soc_open': {
            'dims': ['snapshot'],
            'where': 'position(snapshot) == 0',
            'expression': 'soc == soc_initial + charge * 0.9 - discharge',
        },
        'soc_step': {
            'dims': ['snapshot'],
            'where': 'position(snapshot) > 0',
            'expression': 'soc == shift(soc, along=snapshot, offset=1) + charge * 0.9 - discharge',
        },
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost)'},
}

#: The window model solved whole, over three snapshots: the store fills on spare wind in the first two
#: and has only the third to discharge in, so there is one optimum.
STORAGE = Model('storage', WINDOW, span_sources(3))

#: The one contiguous geometry most window tests share — frozen, so sharing is safe.
WINDOW_AXIS = sps.EachWindow('snapshot', horizon=4, lookahead=0)

#: The overlapping rolling horizon the archive tests solve.
ROLLING_AXIS = sps.EachWindow('snapshot', horizon=4, lookahead=2)
#: The same rolling horizon, each window handing the state of charge at its horizon end to the next.
CARRIED_AXIS = replace(ROLLING_AXIS, carry={'soc_initial': 'soc'})

#: The window model with its cost named twice: `spend` keeps the window's labels
#: (pointwise in `t`, so it can be stitched) and `window_spend` reduces over them
#: (one number per window, so it cannot).
SPENDING = override(
    WINDOW,
    **{
        'expressions.spend': 'sum(p * cost, over=generator)',
        'expressions.window_spend': 'sum(sum(p * cost, over=generator), over=snapshot)',
    },
)


#: Every model above, so a model a test shares is one every solver has answered.
MODELS = tuple(model for model in list(globals().values()) if isinstance(model, Model))


# ---------------------------------------------------------------------------
# activity: what tests/test_activity.py shares with its tests of the inside
# ---------------------------------------------------------------------------

ACTIVITY_RTOL = 1e-9
ACTIVITY_ONLY = frozenset({'activity'})


# ---------------------------------------------------------------------------
# archive: what tests/test_archive.py shares with its tests of the inside
# ---------------------------------------------------------------------------


def archive_question(archive: sps.types.Result | sps.types.Sweep) -> tuple[Spec, Mapping[str, object]]:
    """The pair every verb takes, read off an archive."""
    return archive.spec, archive.sources


def archive_written(spec, sources, out: Path, outputs: frozenset[Output] = frozenset()) -> Path:
    """The archive a solve writes, which is the only way one is made."""
    with sps.solve(spec, sources, archive=out, outputs=outputs):
        return out


#: A mapping named after no dimension, a named expression over no dimension, and a
#: constraint sharing its name with a parameter, which names outside the flat
#: namespace may do.
ARCHIVE_CATALOGED = {
    'dimensions': {'generator': {'dtype': 'str'}, 'bus': {'dtype': 'str', 'description': 'nodes'}},
    'mappings': {'generator': {'site': {'dim': 'bus'}}},
    'parameters': {
        'p_max': {'dims': ['generator'], 'description': 'rating'},
        'cost': {'dims': ['generator']},
        'load': {'dims': ['bus']},
    },
    'variables': {'p': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
    'constraints': {'load': {'dims': ['bus'], 'expression': 'sum(p, over=generator, by=generator[site]) == load'}},
    'expressions': {'spend': {'expression': 'sum(p * cost)', 'description': 'what the dispatch costs'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost)'},
}


def archive_cataloged_sources(north: float) -> dict[str, object]:
    """``_CATALOGED``'s data, *north* the load at the bus whose only generator is rated 100."""
    generators = ['wind', 'gas']
    return {
        'generator': generators,
        'bus': ['north', 'south'],
        'generator.site': pl.DataFrame({'generator': generators, 'site': ['north', 'south']}),
        'p_max': pl.DataFrame({'generator': generators, 'value': [100.0, 200.0]}),
        'cost': pl.DataFrame({'generator': generators, 'value': [1.0, 50.0]}),
        'load': pl.DataFrame({'bus': ['north', 'south'], 'value': [north, 80.0]}),
    }


def archive_columns_of(held: Path) -> set[str]:
    """The columns of a table's file, or of the first slice's where a sweep holds a directory of them."""
    return set(pl.read_parquet_schema(min(held.glob('*.parquet')) if held.is_dir() else held))


def archive_restamped(tree: Path, stamp: dict[str, object] | None, out: Path) -> Path:
    """*tree*, a directory archive, at *out* with *stamp* as its ``format.json``, or none; a zip where *out* is one."""
    if stamp is None:
        (tree / 'format.json').unlink()
    else:
        (tree / 'format.json').write_text(json.dumps(stamp))
    if out.suffix != '.zip':
        return tree.rename(out)
    with zipfile.ZipFile(out, 'w') as zipped:
        for member in sorted(tree.rglob('*')):
            if member.is_file():
                zipped.write(member, member.relative_to(tree).as_posix())
    return out


ARCHIVE_IN_ANOTHER_LAYOUT = {'layout': 0, 'specsolve': '0.0.1a359'}


# ---------------------------------------------------------------------------
# basis: what tests/test_basis.py shares with its tests of the inside
# ---------------------------------------------------------------------------

BASIS_ONLY: frozenset[Output] = frozenset({'basis'})


# ---------------------------------------------------------------------------
# cases: what tests/test_cases.py shares with its tests of the inside
# ---------------------------------------------------------------------------


def cases_tables(sources):
    """A dimension's labels as a Series and every parameter as a table, the shape both lanes take."""
    built = {}
    for name, value in sources.items():
        if not isinstance(value, list):
            built[name] = pl.DataFrame(value)
            continue
        dtype = pl.Int64 if isinstance(value[0], int) else pl.String
        built[name] = pl.Series(name, value, dtype=dtype)
    return built


# ---------------------------------------------------------------------------
# coefficient_fold: what tests/test_coefficient_fold.py shares with its tests of the inside
# ---------------------------------------------------------------------------

COEFFICIENT_FOLD_SPEC = {
    'dimensions': {'i': {'dtype': 'int', 'ordered': True}, 'j': {}},
    'parameters': {
        'a': {'dims': ['i']},
        'b': {'dims': ['i']},
        'c': {'dims': ['j']},
        'd': {'dims': ['i'], 'missing': 'absent'},
        'e': {'dims': ['i'], 'missing': 0},
        'flag': {'dims': ['i'], 'dtype': 'bool', 'missing': False},
        's': {'dims': []},
        'r': {'dims': []},
    },
    'variables': {
        'x': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 10}},
        'y': {'dims': ['i', 'j'], 'bounds': {'lower': 0, 'upper': 10}},
    },
    'expressions': {
        'capped': {'dims': ['i'], 'cases': {'flagged': {'when': 'flag', 'expression': 'a'}}, 'otherwise': 5}
    },
    'objective': {'sense': 'maximize', 'expression': 'sum(x) + sum(y)'},
}

COEFFICIENT_FOLD_SOURCES = {
    'i': [0, 1, 2],
    'j': ['p', 'q'],
    'a': pl.DataFrame({'i': [0, 1, 2], 'value': [3.0, 4.0, 5.0]}),
    'b': pl.DataFrame({'i': [0, 1, 2], 'value': [1.0, 4.0, 2.0]}),
    'c': pl.DataFrame({'j': ['p', 'q'], 'value': [0.5, 1.5]}),
    'd': pl.DataFrame({'i': [0, 2], 'value': [7.0, 8.0]}),
    'e': pl.DataFrame({'i': [0, 2], 'value': [2.0, 4.0]}),
    'flag': pl.DataFrame({'i': [0, 1, 2], 'value': [True, False, True]}),
    's': 2.0,
    'r': 3.0,
}


# ---------------------------------------------------------------------------
# corpus_parity: what tests/test_corpus_parity.py shares with its tests of the inside
# ---------------------------------------------------------------------------


def corpus_parity_check_recorded_duals(name: str, reference: dict[str, Any], run: Any) -> None:
    """*reference*'s recorded duals against the linopy lane, split out so a probe can pass a wrong one."""
    recorded = reference.get('duals')
    if not recorded:
        return
    for constraint, table in recorded.items():
        want = pl.DataFrame(table)
        dims = [c for c in want.columns if c != 'value']
        got = corpus_parity_tidy(run.model.constraints[constraint].dual, dims, want)
        want = want.with_columns(pl.col(d).cast(got.schema[d]) for d in dims).sort(dims)
        assert got[dims].equals(want[dims]), f'{name}.{constraint}: the linopy dual is keyed differently'
        assert got['value'].to_list() == pytest.approx(want['value'].to_list(), rel=reference['rtol'], abs=1e-9), (
            f'{name}.{constraint}: the linopy lane disagrees with {reference["provenance"]}'
        )


def corpus_parity_tidy(dual: Any, dims: list[str], like: pl.DataFrame) -> pl.DataFrame:
    """A linopy dual as ``(dims…, value)``, keyed and sorted like *like*."""
    if not dims:
        return pl.DataFrame({'value': [float(dual.values.reshape(-1)[0])]})
    series = dual.to_series().dropna()
    keys = list(series.index)
    names = list(series.index.names)
    columns = {d: [k[names.index(d)] if isinstance(k, tuple) else k for k in keys] for d in dims}
    table = pl.DataFrame({**columns, 'value': [float(v) for v in series.to_numpy()]})
    return table.with_columns(pl.col(d).cast(like.schema[d]) for d in dims).sort(dims)


# ---------------------------------------------------------------------------
# data_parity: what tests/test_data_parity.py shares with its tests of the inside
# ---------------------------------------------------------------------------


def data_parity_tidy(**cols: list[Any]) -> pl.DataFrame:
    return pl.DataFrame(cols)


def data_parity_written(tmp_path: Path, spec: dict) -> Path:
    """*spec* on disk, because the linopy lane only takes a path."""
    path = tmp_path / 'spec.yaml'
    path.write_text(pyyaml.safe_dump(spec))
    return path


#: A dimension with a mapping.
DATA_PARITY_RELATION_SPEC = {
    'dimensions': {'g': {}, 'b': {'dtype': 'str'}},
    'mappings': {'g': {'b': {'dim': 'b'}}},
    'parameters': {'p_max': {'dims': ['g']}},
    'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
    'constraints': {'k': {'dims': ['b'], 'expression': 'sum(x, over=g, by=g[b]) <= 10'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}

DATA_PARITY_P_MAX = {'p_max': data_parity_tidy(g=['w', 's'], value=[5.0, 5.0])}
DATA_PARITY_MAP = {'g.b': data_parity_tidy(g=['w', 's'], b=['n', 'e'])}


# ---------------------------------------------------------------------------
# dense_sources: what tests/test_dense_sources.py shares with its tests of the inside
# ---------------------------------------------------------------------------

#: 300 by 200, 60,000 rows, enough to take the large-table path.
DENSE_SOURCES_GENERATORS = [f'g{i}' for i in range(300)]
DENSE_SOURCES_HOURS = list(range(200))

DENSE_SOURCES_SPEC = {
    'dimensions': {'g': {}, 't': {'dtype': 'int'}},
    'parameters': {'cap': {'dims': ['g', 't']}},
    'variables': {'p': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
}


def dense_sources_sources(cap: pl.DataFrame) -> dict[str, object]:
    return {'g': DENSE_SOURCES_GENERATORS, 't': DENSE_SOURCES_HOURS, 'cap': cap}


def dense_sources_dense() -> pl.DataFrame:
    return (
        pl.DataFrame({'g': DENSE_SOURCES_GENERATORS})
        .join(pl.DataFrame({'t': DENSE_SOURCES_HOURS}), how='cross')
        .with_columns(value=1.0)
    )


# ---------------------------------------------------------------------------
# empty_entries: what tests/test_empty_entries.py shares with its tests of the inside
# ---------------------------------------------------------------------------

#: `e` has no label: `y`, `over_nothing` and `sized` span it. `cap` never
#: exceeds 100, so `admits_nothing`'s `where` admits no row.
EMPTY_ENTRIES_SPEC = {
    'dimensions': {'g': {}, 'e': {}},
    'parameters': {'cap': {'dims': ['g']}, 'size': {'dims': ['e']}},
    'variables': {
        'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'cap'}},
        'y': {'dims': ['e'], 'bounds': {'lower': 0, 'upper': 'size'}},
    },
    'constraints': {
        'live': {'dims': ['g'], 'expression': 'x + sum(y, over=e) <= 1'},
        'over_nothing': {'dims': ['e'], 'expression': 'y <= size'},
        'admits_nothing': {'dims': ['g'], 'where': 'cap > 100', 'expression': 'x >= 1'},
    },
    'assumptions': {'sized': {'holds': 'size > 0'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}

EMPTY_ENTRIES_SOURCES = {
    'g': ['a', 'b'],
    'e': [],
    'cap': pl.DataFrame({'g': ['a', 'b'], 'value': [2.0, 3.0]}),
    'size': pl.DataFrame(schema={'e': pl.String, 'value': pl.Float64}),
}


#: `flag` has no row and `cap` none above 3, so a `where` that needs either admits
#: nothing; each is over `g` alone, a sixth of the product an entry over
#: `g` and `t` spans. `e` has no label, so a count along it is 0.
EMPTY_ENTRIES_TABLED_SPEC = {
    'dimensions': {'g': {}, 't': {'dtype': 'int'}, 'e': {}},
    'parameters': {
        'flag': {'dims': ['g'], 'dtype': 'bool', 'missing': 'absent'},
        'cap': {'dims': ['g']},
        'on': {'dims': ['g', 'e'], 'dtype': 'bool', 'missing': 'absent'},
    },
    'conditions': {'flagged': {'condition': 'flag'}},
    'variables': {'x': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': 1}}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}

EMPTY_ENTRIES_TABLED_SOURCES = {
    'g': ['a', 'b'],
    't': [1, 2, 3],
    'flag': pl.DataFrame(schema={'g': pl.String, 'value': pl.Boolean}),
    'cap': pl.DataFrame({'g': ['a', 'b'], 'value': [2.0, 3.0]}),
    'e': [],
    'on': pl.DataFrame(schema={'g': pl.String, 'e': pl.String, 'value': pl.Boolean}),
}


#: `active` is true at every `(g, t)`, as PyPSA's is on a network without
#: investment periods; `level` is given at `(a, 1)` alone and filled with 0.
EMPTY_ENTRIES_EVERYWHERE_SOURCES = EMPTY_ENTRIES_TABLED_SOURCES | {
    'active': pl.DataFrame({'g': ['a', 'a', 'a', 'b', 'b', 'b'], 't': [1, 2, 3] * 2, 'value': [True] * 6}),
    'level': pl.DataFrame({'g': ['a'], 't': [1], 'value': [5.0]}),
}
EMPTY_ENTRIES_EVERYWHERE_PARAMETERS = {
    **EMPTY_ENTRIES_TABLED_SPEC['parameters'],
    'active': {'dims': ['g', 't'], 'dtype': 'bool'},
    'level': {'dims': ['g', 't'], 'missing': 0.0},
}


# ---------------------------------------------------------------------------
# evaluate: what tests/test_evaluate.py shares with its tests of the inside
# ---------------------------------------------------------------------------

EVALUATE_SPEC = {
    'dimensions': {
        'snapshot': {'dtype': 'int', 'ordered': True},
        'generator': {'dtype': 'str'},
        'node': {'dtype': 'str'},
    },
    'parameters': {
        'dispatch': {'dims': ['snapshot', 'generator']},
        'cost': {'dims': ['generator']},
    },
    'mappings': {'generator': {'node': {'dim': 'node'}}},
    'expressions': {
        'cost_by_gen': 'dispatch * cost',
        'total_cost': 'sum(dispatch * cost)',
        'served': 'sum(dispatch, over=generator)',
        'by_node': 'sum(dispatch, over=generator, by=generator[node])',
    },
}

EVALUATE_GENERATORS = ['wind', 'gas']


def evaluate_sources() -> dict[str, object]:
    return {
        'snapshot': [0, 1, 2],
        'generator': EVALUATE_GENERATORS,
        'node': ['n1', 'n2'],
        'cost': pl.DataFrame({'generator': EVALUATE_GENERATORS, 'value': [1.0, 50.0]}),
        'dispatch': pl.DataFrame(
            {
                'snapshot': [0, 0, 1, 1, 2, 2],
                'generator': EVALUATE_GENERATORS * 3,
                'value': [10.0, 2.0, 20.0, 3.0, 5.0, 7.0],
            }
        ),
        'generator.node': pl.DataFrame({'generator': EVALUATE_GENERATORS, 'node': ['n1', 'n2']}),
    }


def evaluate_on_the_spec(expression: str | dict) -> pl.DataFrame:
    return sps.evaluate(EVALUATE_SPEC, evaluate_sources(), expression)


# ---------------------------------------------------------------------------
# infeasible_subsystem: what tests/test_infeasible_subsystem.py shares with its tests of the inside
# ---------------------------------------------------------------------------

INFEASIBLE_SUBSYSTEM_SHORT = {
    'dimensions': {'snapshot': {'dtype': 'int', 'ordered': True}, 'tech': {'dtype': 'str'}},
    'parameters': {'demand': {'dims': ['snapshot']}, 'cap': {'dims': ['tech']}},
    'variables': {'p': {'dims': ['snapshot', 'tech'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'constraints': {
        'balance': {'dims': ['snapshot'], 'expression': 'sum(p, over=tech) == demand'},
        'ramp': {'dims': ['tech'], 'expression': 'sum(p, over=snapshot) <= 1000'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
}

INFEASIBLE_SUBSYSTEM_SOURCES = {
    'snapshot': pl.DataFrame({'snapshot': [0, 1]}),
    'tech': pl.DataFrame({'tech': ['gas', 'wind']}),
    'demand': pl.DataFrame({'snapshot': [0, 1], 'value': [60.0, 200.0]}),
    'cap': pl.DataFrame({'tech': ['gas', 'wind'], 'value': [100.0, 50.0]}),
}


# ---------------------------------------------------------------------------
# lp_text: what tests/test_lp_text.py shares with its tests of the inside
# ---------------------------------------------------------------------------


def lp_text_bits(x: float) -> bytes:
    """The bit pattern, so ``-0.0`` and ``0.0`` compare unequal."""
    return struct.pack('<d', x)


# ---------------------------------------------------------------------------
# mps_text: what tests/test_mps_text.py shares with its tests of the inside
# ---------------------------------------------------------------------------

MPS_TEXT_DISPATCH_DATA = {
    'generator': pl.DataFrame({'generator': ['wind', 'gas']}),
    'p_max': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [40.0, 200.0]}),
    'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [1.0, 50.0]}),
    'snapshot': pl.DataFrame({'snapshot': [0, 1, 2, 3]}),
    'load': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [80.0, 60.0, 100.0, 45.0]}),
}

#: The MILP fixture as a loaded model — a ``str`` reaching the API is a path.
MPS_TEXT_COMMITMENT = schema_of(COMMITMENT_YAML)

MPS_TEXT_COMMITMENT_DATA = MPS_TEXT_DISPATCH_DATA | {
    'fix_cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [10.0, 300.0]})
}

#: The quadratic-objective fixture with its objective moved into a row — the
#: other position degree 2 reaches, and the one whose rows would arrive empty.
MPS_TEXT_QUADRATIC_ROW_SPEC = {
    **QUADRATIC_COST.spec,
    'constraints': {
        **QUADRATIC_COST.spec['constraints'],
        'coupled': {'dims': ['g'], 'expression': 'p * p <= 9'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(p, over=g)'},
}

#: A free column beside bounded ones, so the bounds section takes all four of its spellings; ``spill``, which the
#: objective never names; and ``idle``, which nothing names, the column MPS could drop without the file looking wrong.
MPS_TEXT_FREE_SPEC: dict[str, Any] = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'load': {'dims': ['t']}},
    'variables': {
        'p': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 100}},
        'slack': {'dims': ['t']},
        'spill': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 5}},
        'idle': {'dims': ['t'], 'bounds': {'lower': 1, 'upper': 7}},
    },
    'constraints': {'meet': {'dims': ['t'], 'expression': 'p + slack + spill == load'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p, over=t) + sum(slack * 2, over=t)'},
}

MPS_TEXT_FREE_DATA = {'t': [0, 1], 'load': pl.DataFrame({'t': [0, 1], 'value': [30.0, 70.0]})}


# ---------------------------------------------------------------------------
# outputs: what tests/test_outputs.py shares with its tests of the inside
# ---------------------------------------------------------------------------

NO_OUTPUTS: frozenset[Output] = frozenset()
OUTPUTS_SCENARIO = sps.EachLabel('scenario')

type Answer = Result | Sweep


def outputs_live(outputs: frozenset[Output], tmp_path: Path) -> Answer:
    return sps.solve(*DISPATCH.inputs, outputs=outputs)


def outputs_scanned(outputs: frozenset[Output], tmp_path: Path) -> Answer:
    sps.solve(*DISPATCH.inputs, outputs=outputs, archive=tmp_path / 'run')
    return sps.scan_archive(tmp_path / 'run')


def outputs_archived(outputs: frozenset[Output], tmp_path: Path) -> Answer:
    sps.solve(*DISPATCH.inputs, outputs=outputs, archive=tmp_path / 'run.zip')
    archive = sps.read_archive(tmp_path / 'run.zip')
    assert isinstance(archive, sps.types.Result)
    return archive


def outputs_a_sweep(shape: Callable[..., Sweep]) -> Callable[[frozenset[Output], Path], Answer]:
    return lambda outputs, tmp_path: shape(
        tmp_path, DISPATCH_SPEC, scenario_sources(), OUTPUTS_SCENARIO, outputs=outputs
    )


OUTPUTS_RESULTS = [
    pytest.param(outputs_live, id='result'),
    pytest.param(outputs_scanned, id='scanned-result'),
    pytest.param(outputs_archived, id='archived-result'),
]
OUTPUTS_SWEEPS = [pytest.param(outputs_a_sweep(shape), id=f'{name}-sweep') for name, shape in SWEEP_SHAPES.items()]


# ---------------------------------------------------------------------------
# quadratic_constraint: what tests/test_quadratic_constraint.py shares with its tests of the inside
# ---------------------------------------------------------------------------

QUADRATIC_CONSTRAINT_RTOL = 1e-6


def quadratic_constraint_spec(**patch) -> dict:
    return {**QUADRATIC_ROW.spec, **patch}


# ---------------------------------------------------------------------------
# quadratic_objective: what tests/test_quadratic_objective.py shares with its tests of the inside
# ---------------------------------------------------------------------------


def quadratic_objective_spec(expression: str, **patch) -> dict:
    """``QUADRATIC_COST.spec`` with another objective."""
    return {**QUADRATIC_COST.spec, 'objective': {'sense': 'minimize', 'expression': expression}, **patch}


# ---------------------------------------------------------------------------
# reduced_cost: what tests/test_reduced_cost.py shares with its tests of the inside
# ---------------------------------------------------------------------------

REDUCED_COST_RTOL = 1e-6

REDUCED_COST_ONLY: frozenset[Output] = frozenset({'reduced_cost'})

#: Three generators against one balance. Whichever way the balance is
#: written and whichever way the objective points, ``a`` and ``c`` each sit
#: on a bound and ``b`` is the marginal one strictly between its bounds.
REDUCED_COST_G = ['a', 'b', 'c']
REDUCED_COST_SOURCES = {
    'g': REDUCED_COST_G,
    'price': pl.DataFrame({'g': REDUCED_COST_G, 'value': [1.0, 2.0, 3.0]}),
    'floor': pl.DataFrame({'g': REDUCED_COST_G, 'value': [0.0, 0.0, 1.0]}),
    'cap': pl.DataFrame({'g': REDUCED_COST_G, 'value': [3.0, 4.0, 4.0]}),
    'total': pl.DataFrame({'value': [5.0]}),
}


def reduced_cost_spec(
    sense: str, balance: str, objective: str = 'sum(price * p, over=g)', domain: str = 'continuous'
) -> dict:
    """The three generators, with the balance and the objective written as given."""
    return {
        'dimensions': {'g': {'dtype': 'str'}},
        'parameters': {
            'price': {'dims': ['g']},
            'floor': {'dims': ['g']},
            'cap': {'dims': ['g']},
            'total': {'dims': []},
        },
        'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 'floor', 'upper': 'cap'}, 'domain': domain}},
        'constraints': {'balance': {'dims': [], 'expression': balance}},
        'objective': {'sense': sense, 'expression': objective},
    }


REDUCED_COST_CASES = [
    pytest.param('minimize', 'sum(p, over=g) >= total', id='min-ge'),
    pytest.param('minimize', 'total <= sum(p, over=g)', id='min-le-reversed'),
    pytest.param('minimize', 'sum(p, over=g) == total', id='min-eq'),
    pytest.param('maximize', 'sum(p, over=g) <= total', id='max-le'),
    pytest.param('maximize', 'total >= sum(p, over=g)', id='max-ge-reversed'),
    pytest.param('maximize', 'total == sum(p, over=g)', id='max-eq'),
]


def reduced_cost_objective(model_spec: dict, sources: dict, solver_name: str) -> float:
    with sps.solve(model_spec, sources, solver_name=solver_name, outputs=REDUCED_COST_ONLY) as answer:
        return answer.objective


# ---------------------------------------------------------------------------
# relational: what tests/test_relational.py shares with its tests of the inside
# ---------------------------------------------------------------------------


def relational_dispatch_program() -> Program:
    return Program(
        parameters={
            'p_max': Parameter(('generator',)),
            'cost': Parameter(('generator',)),
            'load': Parameter(('snapshot',)),
        },
        variables={
            'p': Variable(
                ('snapshot', 'generator'),
                where=Mask(ParameterComparison('p_max', '>', 0, ('generator',))),
                lower=Constant(0.0, dims=()),
                upper=ParameterReference('p_max', dims=('generator',)),
            )
        },
        constraints={
            'power_balance': Constraint(
                ('snapshot',),
                lhs=Sum(
                    VariableReference('p', dims=('generator', 'snapshot')),
                    over=(Axis('generator'),),
                    dims=('snapshot',),
                ),
                sense='==',
                rhs=ParameterReference('load', dims=('snapshot',)),
            )
        },
        objective=Objective('minimize', relational_total_cost()),
        dimensions={'snapshot': Dimension(dtype='int', ordered=True), 'generator': Dimension()},
    )


def relational_dispatch_sources(gens: pd.DataFrame, load: pd.DataFrame) -> dict:
    return {
        'p_max': gens[['generator', 'p_max']].rename(columns={'p_max': 'value'}),
        'cost': gens[['generator', 'cost']].rename(columns={'cost': 'value'}),
        'load': load,
        'snapshot': load[['snapshot']],
        'generator': gens[['generator']],
    }


#: The smallest string-dimension model: `x` bounded by `cap` over `node`, forced to it by `k`, minimized.
RELATIONAL_NODE_CAP_SPEC = {
    'dimensions': {'node': {'dtype': 'str'}},
    'parameters': {'cap': {'dims': ['node']}},
    'variables': {'x': {'dims': ['node'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'constraints': {'k': {'dims': ['node'], 'expression': 'x >= cap'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(x, over=node)'},
}


def relational_total_cost() -> Sum:
    """``sum(p * cost, over=[generator, snapshot])``, the objective both programs here minimize."""
    p = VariableReference('p', dims=('generator', 'snapshot'))
    product = Multiply(p, ParameterReference('cost', dims=('generator',)), dims=p.dims)
    return Sum(product, over=(Axis('generator'), Axis('snapshot')), dims=())


# ---------------------------------------------------------------------------
# resolution_parity: what tests/test_resolution_parity.py shares with its tests of the inside
# ---------------------------------------------------------------------------

#: Where-strings that must build *identically* on both lanes, covering every
#: resolved condition type (see the exhaustiveness test below). The dimension
#: comparisons are always-true: a condition that removes every variable from a
#: constraint row is pinned separately below.
#: What each of them is set into ``DISPATCH_SPEC`` with: a bare name and a count
#: test that a row exists, so the names they read are declared sparse.
RESOLUTION_PARITY_SPEC = {'parameters.p_max.missing': 'absent', 'parameters.load.missing': 'absent'}

RESOLUTION_PARITY_ACCEPTED = [
    'True',
    'p_max',
    'p_max > 0',
    'snapshot >= 0',
    'position(snapshot) >= 0',
    'NOT p_max > 150',
    'p_max > 0 AND snapshot >= 0',
    'p_max > 0 OR snapshot >= 0',
    #: Folded to `p_max > 0` at load; the claim is that a file may say it.
    'p_max > 0 AND True',
    #: The one position a literal survives to: alone, and false.
    'False',
    #: Two parameters compared, with arithmetic on a side, a count reducing a
    #: dimension away, and a condition read at the neighbouring coordinate.
    'p_max > cost',
    'p_max >= 0.5 * p_max',
    'count(load, over=snapshot) >= 1',
    'p_max > 0 OR shift(load > 100, along=snapshot, offset=1)',
]


# ---------------------------------------------------------------------------
# row_reader: what tests/test_row_reader.py shares with its tests of the inside
# ---------------------------------------------------------------------------

#: Two variables in one row, and a coefficient that only data knows — the two
#: things a rendered coordinate and a built read exist for.
ROW_READER_COMMITMENT: dict[str, Any] = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}, 'g': {'dtype': 'str'}},
    'parameters': {'p_max': {'dims': ['g']}, 'load': {'dims': ['t']}},
    'variables': {
        'p': {'dims': ['t', 'g'], 'bounds': {'lower': 0, 'upper': 'p_max'}},
        'u': {'dims': ['t', 'g'], 'domain': 'binary'},
    },
    'constraints': {
        'commit': {'dims': ['t', 'g'], 'expression': 'p <= p_max * u'},
        'balance': {'dims': ['t'], 'expression': 'sum(p, over=g) == load'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
}

ROW_READER_COMMITMENT_DATA = {
    't': [0, 1],
    'g': ['wind', 'gas'],
    'p_max': pl.DataFrame({'g': ['wind', 'gas'], 'value': [40.0, 200.0]}),
    'load': pl.DataFrame({'t': [0, 1], 'value': [80.0, 60.0]}),
}


# ---------------------------------------------------------------------------
# sink_refusal: what tests/test_sink_refusal.py shares with its tests of the inside
# ---------------------------------------------------------------------------

#: A pure LP: every sink takes it whole.
SINK_REFUSAL_PLAIN = {
    'dimensions': {'g': {'dtype': 'str'}},
    'parameters': {'cost': {'dims': ['g']}},
    'variables': {'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}}},
    'constraints': {'total': {'dims': [], 'expression': 'sum(p, over=g) <= 5'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost, over=g)'},
}

SINK_REFUSAL_SOURCES = {'g': ['a', 'b'], 'cost': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 3.0]})}

#: The same model with a set on it, which HiGHS has no concept of.
SINK_REFUSAL_WITH_A_SET = SINK_REFUSAL_PLAIN | {'sos': {'pick': {'variable': 'p', 'along': 'g', 'type': 1}}}

#: The same model with an integer decision.
SINK_REFUSAL_INTEGRAL = SINK_REFUSAL_PLAIN | {
    'variables': {'p': {'dims': ['g'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 10}}}
}


def sink_refusal_of(spec, sink: str, sources=SINK_REFUSAL_SOURCES) -> str | None:
    """What `Model.check_sink` says of *sink*, or ``None`` where it takes the build."""
    with sps.build(spec, dict(sources)) as model:
        try:
            model.check_sink(sink)
        except SpecsolveError as refused:
            return str(refused)
    return None


# ---------------------------------------------------------------------------
# slack: what tests/test_slack.py shares with its tests of the inside
# ---------------------------------------------------------------------------


def slack_spec(rows: dict[str, str], domain: str = 'continuous') -> dict:
    return {
        'variables': {
            'x': {'dims': [], 'bounds': {'lower': -10, 'upper': 10}, 'domain': domain},
            'y': {'dims': [], 'bounds': {'lower': -10, 'upper': 10}},
        },
        'constraints': {name: {'dims': [], 'expression': written} for name, written in rows.items()},
        'objective': {'sense': 'minimize', 'expression': 'x + y'},
    }


# ---------------------------------------------------------------------------
# solve_over: what tests/test_solve_over.py shares with its tests of the inside
# ---------------------------------------------------------------------------

#: Dispatch, declaring no scenario: the slice column never appears in the model.
SOLVE_OVER_DISPATCH = DISPATCH_SPEC


def solve_over_p_max_as_a_path(directory) -> tuple[dict[str, object], pl.DataFrame]:
    """The scenario sources with `p_max` written under *directory* and given as its file name, beside the table."""
    sources = scenario_sources()
    table = sources.pop('p_max')
    assert isinstance(table, pl.DataFrame)
    table.write_parquet(directory / 'p_max.parquet')
    return {**sources, 'p_max': 'p_max.parquet'}, table


# ---------------------------------------------------------------------------
# solve_over_archive: what tests/test_solve_over_archive.py shares with its tests of the inside
# ---------------------------------------------------------------------------

SOLVE_OVER_ARCHIVE_PRICED_AXIS = sps.EachWindow('snapshot', horizon=3, lookahead=3)
SOLVE_OVER_ARCHIVE_CARRIED = replace(SOLVE_OVER_ARCHIVE_PRICED_AXIS, carry={'soc_initial': 'soc'})


def solve_over_archive_scenarios(spec: dict = DISPATCH_SPEC, sources: dict | None = None):
    """The scenario sweep of *spec* over *sources*, archived where it is given."""
    return lambda out: sps.solve_over(spec, sources or scenario_sources(), sps.EachLabel('scenario'), archive=out)


# ---------------------------------------------------------------------------
# solver_conformance: what tests/test_solver_conformance.py shares with its tests of the inside
# ---------------------------------------------------------------------------


class Divergence(NamedTuple):
    """One field a solver answers wrongly, which the suite holds it to until the bug is fixed.

    Attributes:
        answer: What the solver gives in that field. Any other answer fails.
        issue: The issue that tracks the bug.
        why: Where the answer comes from.
    """

    answer: Any
    issue: int
    why: str


#: Every bug the suite knows of, by ``(solver, model, field)``.
SOLVER_CONFORMANCE_DIVERGENCES: Mapping[tuple[str, str, str], Divergence] = {
    ('xpress', 'limit_before_a_solution', 'termination'): Divergence(
        'unknown',
        2279,
        'the sink reads solstatus, which is NOTFOUND, and not stopstatus, which names the limit',
    ),
}


class Difference(NamedTuple):
    """One field of an answer that is not what it has to be.

    Attributes:
        got: What the solver under test answered, which a ``DIVERGENCES`` entry pins.
        wanted: What it was checked against, as the failure prints it.
    """

    got: Any
    wanted: str

    def __str__(self) -> str:
        return f'{self.got!r}, {self.wanted}'


def solver_conformance_unaccepted(
    found: Mapping[str, Difference], declared: Mapping[str, Divergence]
) -> dict[str, str]:
    """Each difference in *found* that *declared* does not accept, with the answer it accepts where it names one."""
    unaccepted = {}
    for name, difference in found.items():
        if name not in declared:
            unaccepted[name] = str(difference)
        elif difference.got != declared[name].answer:
            unaccepted[name] = (
                f'{difference}; DIVERGENCES accepts only {declared[name].answer!r} (#{declared[name].issue})'
            )
    return unaccepted


# ---------------------------------------------------------------------------
# start: what tests/test_start.py shares with its tests of the inside
# ---------------------------------------------------------------------------

START_BASIS_ONLY: frozenset[Output] = frozenset({'basis'})

#: One set of numbers over 44 snapshots, so a build over fewer is a subset of it.
START_FULL = busy_sources(list(range(44)))


def start_snapshots(n: int) -> dict[str, Any]:
    """The first *n* snapshots of [`FULL`][], the same numbers at each."""
    kept = {name: START_FULL[name].filter(pl.col('snapshot') < n) for name in ('cost', 'load')}
    return {**START_FULL, **kept, 'snapshot': list(range(n))}


# ---------------------------------------------------------------------------
# a mixed-integer model starts from values
# ---------------------------------------------------------------------------

#: Two items that fit together, worth 8 + 2, far short of the optimum of 56.
START_TWO_ITEMS = pl.DataFrame({'item': ['item1', 'item2'], 'value': [1.0, 1.0]})


def start_knapsack_draws(**capacity: float) -> dict[str, pl.DataFrame]:
    """The knapsack once per draw, its capacity carrying the `draw` column a sweep cuts on."""
    drawn = pl.DataFrame({'draw': list(capacity), 'value': list(capacity.values())})
    return {**KNAPSACK.sources, 'capacity': drawn}


#: Two draws of the knapsack, each a whole model.
START_DRAWS = start_knapsack_draws(a=20.0, b=20.0)

START_BY_DRAW = sps.EachLabel('draw')


# ---------------------------------------------------------------------------
# timings: what tests/test_timings.py shares with its tests of the inside
# ---------------------------------------------------------------------------

TIMINGS_SPEC = {
    'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
    'parameters': {'load': {'dims': ['t']}},
    'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0}}, 'q': {'dims': ['t'], 'bounds': {'lower': 0}}},
    'constraints': {
        'balance': {'dims': ['t'], 'expression': 'p + q == load'},
        'cap': {'dims': ['t'], 'expression': 'p <= 3'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(p + 2 * q, over=t)'},
}
TIMINGS_DATA = {'t': [0, 1, 2], 'load': pl.DataFrame({'t': [0, 1, 2], 'value': [5.0, 4.0, 6.0]})}
TIMINGS_GROWN = {'t': [0, 1, 2, 3], 'load': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [5.0, 4.0, 6.0, 1.0]})}

TIMINGS_BUILD = [
    ('variables', 'p'),
    ('variables', 'q'),
    ('constraints', 'balance'),
    ('constraints', 'cap'),
    ('objective', None),
    ('matrix', None),
    ('sink_tables', None),
]


TIMINGS_GROUPED = {
    'dimensions': {'generator': {'dtype': 'str'}, 'bus': {'dtype': 'str'}},
    'mappings': {'generator': {'bus': {'dim': 'bus'}}},
    'parameters': {'p_max': {'dims': ['generator']}, 'load': {'dims': ['bus']}},
    'variables': {'p': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 'p_max'}}},
    'constraints': {'balance': {'dims': ['bus'], 'expression': 'sum(p, over=generator, by=generator[bus]) >= load'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p, over=generator)'},
}
TIMINGS_GROUPED_DATA = {
    'bus': ['north', 'south'],
    'generator': ['g1', 'g2'],
    'generator.bus': pl.DataFrame({'generator': ['g1', 'g2'], 'bus': ['north', 'south']}),
    'p_max': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [10.0, 10.0]}),
    'load': pl.DataFrame({'bus': ['north', 'south'], 'value': [4.0, 6.0]}),
}


# ---------------------------------------------------------------------------
# update: what tests/test_update.py shares with its tests of the inside
# ---------------------------------------------------------------------------

#: Which plants may serve which zone, and how well. Every coefficient of
#: `examples/dispatch.yaml` is a 1 and its objective has no constant, so this
#: model moves what that one cannot: a coefficient, a coefficient's column, a
#: coefficient's row, and the objective constant.
UPDATE_ZONES = ['north', 'south']
UPDATE_PLANTS = ['a', 'b', 'c', 'd']
UPDATE_REACH = {
    'dimensions': {'zone': {'dtype': 'str'}, 'plant': {'dtype': 'str'}},
    'parameters': {
        'reach': {'dims': ['zone', 'plant'], 'missing': 0},
        'cost': {'dims': ['plant']},
        'demand': {'dims': ['zone']},
        'levy': {'dims': []},
    },
    'variables': {'p': {'dims': ['plant'], 'bounds': {'lower': 0, 'upper': 100}}},
    'constraints': {'meet': {'dims': ['zone'], 'expression': 'sum(reach * p, over=plant) >= demand'}},
    #: `levy` is the objective's **constant**: the one term with no column.
    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost) + levy'},
}


def update_reaching(*served: tuple[str, str, float]) -> pl.DataFrame:
    """A `reach` table. An absent row is a zero coefficient (the data-attachment rules), so it drops the coefficient."""
    return pl.DataFrame(
        {'zone': [z for z, _, _ in served], 'plant': [p for _, p, _ in served], 'value': [v for _, _, v in served]},
        schema={'zone': pl.String, 'plant': pl.String, 'value': pl.Float64},
    )


def update_reach_sources() -> dict[str, pl.DataFrame]:
    """North reached by the two cheap plants, south by the two dear ones."""
    return {
        'zone': pl.DataFrame({'zone': UPDATE_ZONES}),
        'plant': pl.DataFrame({'plant': UPDATE_PLANTS}),
        'reach': update_reaching(('north', 'a', 1.0), ('north', 'b', 1.0), ('south', 'c', 1.0), ('south', 'd', 1.0)),
        'cost': pl.DataFrame({'plant': UPDATE_PLANTS, 'value': [1.0, 2.0, 3.0, 4.0]}),
        'demand': pl.DataFrame({'zone': UPDATE_ZONES, 'value': [60.0, 30.0]}),
        'levy': pl.DataFrame({'value': [5.0]}),
    }


#: One parameter in each role: `cap` a bound, `demand` a constant, `price`
#: a cost, and `on` and `eff` unused until a case writes them in.
UPDATE_ROLES = {
    'dimensions': {'generator': {'dtype': 'str'}},
    'parameters': {
        'cap': {'dims': ['generator']},
        'on': {'dims': ['generator']},
        'eff': {'dims': ['generator']},
        'price': {'dims': ['generator']},
        'demand': {'dims': []},
    },
    'variables': {'p': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'constraints': {'meet': {'dims': [], 'expression': 'sum(p, over=generator) >= demand'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p * price)'},
}
UPDATE_ROLE_GENERATORS = ['a', 'b']
UPDATE_ROLE_DATA = {
    'generator': UPDATE_ROLE_GENERATORS,
    'cap': pl.DataFrame({'generator': UPDATE_ROLE_GENERATORS, 'value': [10.0, 10.0]}),
    'on': pl.DataFrame({'generator': UPDATE_ROLE_GENERATORS, 'value': [1.0, 1.0]}),
    'eff': pl.DataFrame({'generator': UPDATE_ROLE_GENERATORS, 'value': [1.0, 1.0]}),
    'price': pl.DataFrame({'generator': UPDATE_ROLE_GENERATORS, 'value': [1.0, 2.0]}),
    'demand': pl.DataFrame({'value': [8.0]}),
}

#: `eff` scales `p` on each generator's own row, after `meet`'s, so a changed
#: coefficient sits in a row the matrix does not start with.
UPDATE_PER_ROW = override(
    UPDATE_ROLES, **{'constraints.limit': {'dims': ['generator'], 'expression': 'eff * p <= cap'}}
)
