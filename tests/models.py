"""The models tests share, each with its data and what an answer to it has to be.

A test takes a model from here, never from another test's module, and
``test_suite_layout.py`` holds the suite to that:

    with sps.solve(*MIP.inputs, 'gurobi') as result: ...

A ``Model`` declared here is in ``MODELS`` by being declared, and
``test_solver_conformance.py`` runs each of them on every installed solver. A
model a sweep cuts is a spec beside the function that makes its data, since the
length of that data is what its tests vary. A model is small enough to read
here and to solve under a size-limited licence.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

import specsolve as sps
from tests.fixtures import DISPATCH_SPEC, expanded, override

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mathspec import Spec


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
        rhs: Each constraint's right-hand side by row, on an infeasible model
            whose columns are held only by a lower bound of zero; its ray is
            the certificate ``Σ weight · rhs > 0``.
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
    rhs: Mapping[str, list[float]] | None = None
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
    'highs': lambda solver: int(solver._handle.getInfo().simplex_iteration_count),
    'gurobi': lambda solver: int(solver._m.IterCount),
    'xpress': lambda solver: int(solver._p.attributes.simplexiter),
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

#: ``p`` is held below a load it has to equal.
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

#: Two rows that cannot both hold, and no bound in the argument: ``p`` is held
#: only by a lower bound of zero, which delivers nothing into the combination,
#: so the certificate is the simple ``Σ weight * rhs > 0``.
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
    rhs={'demand': SHORT_NEED, 'limit': SHORT_CAP},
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
