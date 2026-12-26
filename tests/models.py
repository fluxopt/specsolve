"""The models tests share, each with its data and what an answer to it has to be.

A test takes a model from here, never from another test's module, and
``test_suite_layout.py`` holds the suite to that:

    with sps.solve(*MIP.inputs, solver_name='gurobi') as result: ...

A ``Model`` declared here is in ``MODELS`` by being declared, and
``test_solver_conformance.py`` runs each of them on every installed solver. A
model a sweep cuts is a spec beside the function that makes its data, since the
length of that data is what its tests vary. A model is small enough to read
here and to solve under a size-limited licence. Data that is pandas comes
from a function that imports pandas in its own body, so this module loads on a
bare install.
"""

from __future__ import annotations

import itertools
import struct
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import polars as pl
import polars.selectors as cs
import pytest
from mathspec import override, to_spec

import specsolve as sps
from tests.helpers import EXAMPLES_DIR, SPECS, named_spec, patched_file

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence
    from pathlib import Path

    from mathspec import Spec

    from specsolve.types import Output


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
    spec: Spec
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
    def inputs(self) -> tuple[Spec, dict[str, Any]]:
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


# ---------------------------------------------------------------------------
# dispatch: `examples/dispatch.yaml`, and its math as a dict to vary
# ---------------------------------------------------------------------------

DISPATCH_YAML = EXAMPLES_DIR / 'dispatch.yaml'

DISPATCH_SPEC = named_spec('dispatch')

#: Generators of ``examples/dispatch.yaml``, and the snapshot count. Distinct
#: costs, so the optimal vertex is unique and primals are comparable across
#: lanes.
DISPATCH_GENERATORS = ('wind', 'solar', 'gas')
DISPATCH_P_MAX = (100.0, 60.0, 200.0)
DISPATCH_COST = (1.0, 2.0, 50.0)
DISPATCH_SNAPSHOTS = 48


def dispatch_load() -> np.ndarray:
    """The load series both shapes below carry — one draw, one seed."""
    rng = np.random.default_rng(3)
    return (rng.uniform(0.2, 0.8, DISPATCH_SNAPSHOTS) * sum(DISPATCH_P_MAX)).round(3)


def dispatch_inputs():
    """Dispatch data as pandas — the shape the linopy lane takes."""
    import pandas as pd

    return {
        'p_max': pd.Series(dict(zip(DISPATCH_GENERATORS, DISPATCH_P_MAX, strict=True))),
        'cost': pd.Series(dict(zip(DISPATCH_GENERATORS, DISPATCH_COST, strict=True))),
        'load': pd.Series(dispatch_load(), index=pd.RangeIndex(DISPATCH_SNAPSHOTS, name='snapshot')),
        'snapshot': pd.RangeIndex(DISPATCH_SNAPSHOTS, name='snapshot'),
        'generator': list(DISPATCH_GENERATORS),
    }


def dispatch_table_inputs():
    """The same data as tidy tables — the shape the engine documents."""
    generators = list(DISPATCH_GENERATORS)
    return {
        'p_max': pl.DataFrame({'generator': generators, 'value': list(DISPATCH_P_MAX)}),
        'cost': pl.DataFrame({'generator': generators, 'value': list(DISPATCH_COST)}),
        'load': pl.DataFrame({'snapshot': list(range(DISPATCH_SNAPSHOTS)), 'value': dispatch_load()}),
        'snapshot': pl.DataFrame({'snapshot': range(DISPATCH_SNAPSHOTS)}),
        'generator': pl.DataFrame({'generator': generators}),
    }


def load_by_scenario(names: list[str]) -> pl.DataFrame:
    """The dispatch load once per name, keyed by a ``scenario`` column: what a sweep of ``dispatch.yaml`` cuts."""
    return pl.concat(
        [
            pl.DataFrame({'snapshot': range(DISPATCH_SNAPSHOTS), 'value': dispatch_load()}).with_columns(
                pl.lit(name).alias('scenario')
            )
            for name in names
        ]
    )


def dispatch_spec_inputs():
    """``DISPATCH_SPEC``'s data as pandas, labels included — one mapping, both lanes."""
    import pandas as pd

    return {
        'p_max': pd.Series({'wind': 100.0, 'gas': 200.0}),
        'cost': pd.Series({'wind': 0.0, 'gas': 50.0}),
        'load': pd.Series([80.0] * 4, index=pd.RangeIndex(4, name='snapshot')),
        'snapshot': pd.RangeIndex(4, name='snapshot'),
        'generator': ['wind', 'gas'],
    }


def dispatch_spec_path(directory: Path, **patch: Any) -> Path:
    """``DISPATCH_SPEC``, varied and written to disk unloaded — the linopy lane only takes a path."""
    return patched_file(directory, 'dispatch', patch)


def scaled_dispatch(n_generators: int, n_snapshots: int) -> tuple[Spec, dict]:
    """``DISPATCH_SPEC`` widened to the given size, with data to match."""
    generators = [f'g{i}' for i in range(n_generators)]
    data = {
        'generator': generators,
        'p_max': pl.DataFrame({'generator': generators, 'value': [100.0 + i for i in range(n_generators)]}),
        'cost': pl.DataFrame({'generator': generators, 'value': [1.0 + i / 8 for i in range(n_generators)]}),
        'snapshot': pl.DataFrame({'snapshot': list(range(n_snapshots))}),
        'load': pl.DataFrame(
            {'snapshot': list(range(n_snapshots)), 'value': [50.0 + t % 7 for t in range(n_snapshots)]}
        ),
    }
    return DISPATCH_SPEC, data


# ---------------------------------------------------------------------------
# continuous
# ---------------------------------------------------------------------------

LP = Model(
    'lp',
    named_spec('lp'),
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
    named_spec(
        'no_rows',
        {
            'parameters': {'cap': {'dims': ['t']}},
            'constraints': {'lim': {'dims': ['t'], 'expression': 'p <= cap'}},
            'objective': {'expression': 'sum(p, over=t) + 5'},
        },
    ),
    {'t': [0, 1], 'cap': pl.DataFrame({'t': [0, 1], 'value': [3.0, 4.0]})},
    unique_duals=True,
)

#: A convex quadratic objective, with a linear term beside the quadratic one:
#: a handoff that passed only ``Q`` drops it.
QP = Model(
    'quadratic_objective',
    named_spec(
        'quadratic_cost',
        {
            'parameters': {'weight': None, 'toll': {'dims': ['g']}},
            'objective': {'expression': 'sum(p * p + p * q + q * q + q * toll, over=g)'},
        },
    ),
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
    named_spec('no_rows'),
    {'t': [0, 1]},
    unique_duals=True,
)

#: A vertex worked out by hand, on which every basis status but ``superbasic``
#: appears: a column strictly inside its bounds, one at a bound, one whose
#: bounds are equal, and a row binding from each side next to one that is loose.
VERTEX = Model(
    'every_basis_status',
    named_spec('every_basis_status'),
    {},
)

#: Two generators, two variables over them, one row tying them together. Small
#: enough that the optimum is arithmetic: the quadratic cost spreads output
#: evenly where a linear one would fill the cheapest first.
QUADRATIC_COST = Model(
    'quadratic_cost',
    named_spec('quadratic_cost'),
    {
        'g': ['a', 'b'],
        'need': pl.DataFrame({'value': [4.0]}),
        'weight': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 3.0]}),
    },
    determined=False,
)


def quadratic_objective_spec(expression: str, **patch) -> Spec:
    """``QUADRATIC_COST.spec`` with another objective."""
    return named_spec('quadratic_cost', {'objective': {'expression': expression}}, patch)


#: ``p·q >= floor`` per generator, with a linear cap over the pair. Four
#: columns, so it runs under the bundled licence — and the optimum is
#: arithmetic: at the bound ``p = q = 2`` on each generator.
QUADRATIC_ROW = Model(
    'quadratic_row',
    named_spec(
        'quadratic_cost',
        {
            'parameters': {'need': None, 'weight': None, 'floor': {'dims': []}},
            'constraints': {
                'meet': None,
                'cap': {'dims': [], 'expression': 'sum(p, over=g) <= 9'},
                'coupled': {'dims': ['g'], 'expression': 'p * q >= floor'},
            },
            'objective': {'expression': 'sum(p + q, over=g)'},
        },
    ),
    {'g': ['a', 'b'], 'floor': pl.DataFrame({'value': [4.0]})},
)


BUSY_SNAPSHOTS = list(range(40))
BUSY_GENERATORS = [f'g{i}' for i in range(6)]
_BUSY_SPEC = named_spec('dispatch', {'parameters': {'cost': {'dims': ['snapshot', 'generator']}}})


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
    override(
        _BUSY_SPEC,
        [
            {
                'parameters': {'cap': {'dims': ['generator']}},
                'constraints': {'capped': {'dims': ['generator'], 'expression': 'sum(p, over=snapshot) <= cap'}},
            }
        ],
    ),
    busy_sources() | {'cap': pl.DataFrame({'generator': BUSY_GENERATORS, 'value': [4000.0] * len(BUSY_GENERATORS)})},
)


# ---------------------------------------------------------------------------
# discrete
# ---------------------------------------------------------------------------

MIP = Model(
    'mip',
    named_spec('mip'),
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
    named_spec('no_rows', {'variables': {'p': {'domain': 'integer'}}}),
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
    named_spec('knapsack'),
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

#: Its data is :func:`commitment_inputs`.
COMMITMENT_YAML = (SPECS / 'commitment.yaml').read_text()


def commitment_inputs():
    """Data for the unit-commitment MILP of ``tests.models.COMMITMENT_YAML``."""
    import pandas as pd

    rng = np.random.default_rng(5)
    n_s = 24
    p_max = pd.Series({'coal': 120.0, 'gas': 80.0, 'peaker': 60.0})
    data = {
        'p_max': p_max,
        'cost': pd.Series({'coal': 10.0, 'gas': 30.0, 'peaker': 90.0}),
        'fix_cost': pd.Series({'coal': 400.0, 'gas': 150.0, 'peaker': 20.0}),
        'load': pd.Series(
            (rng.uniform(0.3, 0.9, n_s) * p_max.sum()).round(1),
            index=pd.RangeIndex(n_s, name='snapshot'),
        ),
    }
    return data | {
        'snapshot': pd.RangeIndex(n_s, name='snapshot'),
        'generator': pd.Index(p_max.index, name='generator'),
    }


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


def sos_spec(sos_type: int) -> Spec:
    """The base model with one set over ``take``'s ``size`` dimension."""
    return named_spec('sos_base', {'sos': {'pick': {'variable': 'take', 'along': 'size', 'type': sos_type}}})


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


SOS2_NO_ROWS = Model('sos2_no_rows', sos_spec(2), SOS_DATA, reference=to_spec(sos_spec(2)).expand())

_SOS2_AND_A_ROW = override(sos_spec(2), [{'constraints': {'total': {'dims': [], 'expression': 'sum(take) <= 100'}}}])

#: The sets beside one row that does not bind.
SOS2 = Model('sos2', _SOS2_AND_A_ROW, SOS_DATA, reference=to_spec(_SOS2_AND_A_ROW).expand())


# ---------------------------------------------------------------------------
# no optimum
# ---------------------------------------------------------------------------

#: ``p`` is capped below a load it has to equal.
INFEASIBLE = Model(
    'infeasible_by_a_bound',
    named_spec(
        'lp',
        {
            'parameters': {'price': None},
            'variables': {'p': {'bounds': {'upper': 1}}},
            'constraints': {'meet': {'expression': 'p == load'}},
            'objective': {'expression': 'sum(p)'},
        },
    ),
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
    named_spec('infeasible_lp'),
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
    named_spec('mip', {'constraints': {'floor': {'dims': ['one'], 'expression': 'sum(x * w, over=i) >= cap + 1'}}}),
    MIP.sources,
    termination=('infeasible',),
    has_primal=False,
)

#: ``p`` has no upper bound and the objective rewards it. A presolve that
#: meets the unbounded ray before it has a feasible point cannot tell
#: unbounded from infeasible, and Gurobi's stops there.
UNBOUNDED = Model(
    'unbounded',
    named_spec(
        'no_rows',
        {
            'parameters': {'load': {'dims': ['t']}},
            'variables': {'p': {'bounds': {'upper': None}}},
            'constraints': {'meet': {'dims': ['t'], 'expression': 'p >= load'}},
        },
    ),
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


WINDOW = named_spec('swept_window')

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
SPENDING = named_spec(
    'swept_window',
    {
        'expressions': {
            'spend': 'sum(p * cost, over=generator)',
            'window_spend': 'sum(sum(p * cost, over=generator), over=snapshot)',
        }
    },
)


# ---------------------------------------------------------------------------
# update: what tests/test_update.py changes beside the models above
# ---------------------------------------------------------------------------


def _tables(dim: str, labels: Sequence[Any], **values: Sequence[Any]) -> dict[str, pl.DataFrame]:
    """One table over the *labels* of *dim* for each of *values*."""
    return {name: pl.DataFrame({dim: labels, 'value': column}) for name, column in values.items()}


#: Two families of cuts over the capacity of each generator: a cut more is a row more, a generator a column more, each before others.
BENDERS_MASTER = Model(
    'benders_master',
    to_spec(EXAMPLES_DIR / 'benders' / 'master.yaml'),
    {'generator': ['g0', 'g1', 'g2'], 'cut': [0, 1, 2], 'fcut': [0, 1]}
    | _tables('generator', ['g0', 'g1', 'g2'], invest=[6.3, 6.16, 6.02])
    | _tables('cut', [0, 1, 2], cut_const=[500.0, 590.0, 627.0])
    | _tables('fcut', [0, 1], fcut_const=[-40.0, -43.0])
    | {
        'cut_slope': pl.DataFrame(
            [(c, f'g{g}', -(4 + g) * (1 + c) ** 0.5) for c in range(3) for g in range(3)],
            schema=['cut', 'generator', 'value'],
            orient='row',
        ),
        'fcut_slope': pl.DataFrame(
            [(f, f'g{g}', -1 - 0.1 * f * g) for f in range(2) for g in range(3)],
            schema=['fcut', 'generator', 'value'],
            orient='row',
        ),
    },
)

#: Whole units of each size packed into a room, and what is left of it: a size more is a column before the last one, and `size` is given by position.
PACKED = Model(
    'packed',
    named_spec(
        'over_g',
        {
            'parameters': {name: {'dims': ['g'], 'missing': 0} for name in ('size', 'worth')},
            'variables': {'x': {'domain': 'integer'}, 'z': {'dims': [], 'bounds': {'lower': 0, 'upper': 1}}},
            'constraints': {'room': {'dims': [], 'expression': 'sum(size * x) + z <= 7'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(worth * x) + 0.1 * z'},
        },
    ),
    {'g': ['a', 'b'], 'size': [5.0, 3.0]} | _tables('g', ['a', 'b'], worth=[1.0, 1.0]),
    determined=False,
)

MASKED_GENERATORS = [f'g{i}' for i in range(5)]
MASKED_SNAPSHOTS = list(range(30))


def masked_sources(
    snapshots: Sequence[int] = MASKED_SNAPSHOTS, generators: Sequence[str] = MASKED_GENERATORS
) -> dict[str, Any]:
    """Data for `update_masked` in which a coordinate has the same numbers whichever others there are, so an optimum is unique and labels may go and come."""
    rng = np.random.default_rng(0)
    whole = [(t, f'g{g}') for t in range(60) for g in range(8)]

    def by_both(low: float, high: float) -> pl.DataFrame:
        table = pl.DataFrame(whole, schema=['t', 'g'], orient='row')
        table = table.with_columns(pl.Series('value', rng.uniform(low, high, len(whole))))
        return table.filter(pl.col('t').is_in(snapshots) & pl.col('g').is_in(generators))

    on = by_both(-0.3, 1.0)
    need = pl.DataFrame({'t': range(60), 'value': rng.uniform(-3.0, 20.0, 60)}).filter(pl.col('t').is_in(snapshots))
    return {
        't': snapshots,
        'g': generators,
        'on': on,
        'cap': by_both(1.0, 5.0),
        'eff': by_both(0.5, 1.0),
        'cost': by_both(1.0, 30.0),
        'need': need,
        'fuel': pl.DataFrame({'g': generators, 'value': [25.0 + int(g[1:]) for g in generators]}),
    }


#: Every column, row and coefficient is there or not by the data.
MASKED = Model(
    'masked_dispatch', named_spec('update_masked'), masked_sources(MASKED_SNAPSHOTS[:8], MASKED_GENERATORS[:3])
)

KINDS_OF_UPDATE = Model(
    'kinds_of_update',
    named_spec('kinds_of_update'),
    {'unit': ['a', 'b'], 'cut': [1, 2]}
    | _tables(
        'unit', ['a', 'b'], cap=[50.0, 80.0], avail=[0.5, 0.9], eff=[0.4, 0.9], per_eff=[2.0, 1.0], xbar=[1.0, 2.0],
        dev=[1.0, 2.0], on=[1.0, 1.0],
    )
    | _tables('cut', [1, 2], most=[90.0, 80.0]),
)  # fmt: skip

UPDATE_FORMULAS = Model(
    'update_formulas',
    named_spec('update_formulas'),
    {'t': [3, 5, 7], 'levy': 5.0}
    | _tables('t', [3, 5, 7], cap=[4.0, 5.0, 6.0], price=[1.0, 2.0, 4.0], eff=[1.0, 0.7, 0.8])
    | _tables('t', [3, 7], need=[1.0, 3.0]),
)

#: A cost that is a product of two parameters, and no other entry that reads them and could be refused first.
ONE_PRODUCT = Model(
    'one_product',
    named_spec(
        'over_t',
        {
            'parameters': {'eff': {'dims': ['t']}, 'price': {'dims': ['t']}},
            'objective': {'sense': 'maximize', 'expression': 'sum(eff * price * x)'},
        },
    ),
    {'t': [0, 1, 2]} | _tables('t', [0, 1, 2], eff=[1.0, 0.5, 2.0], price=[1.0, 2.0, 4.0]),
)

UPDATE_CONDITIONS = Model(
    'update_conditions',
    named_spec('update_conditions'),
    {'g': ['a', 'b', 'c'], 'cap': 7.0}
    | _tables(
        'g', ['a', 'b', 'c'], on=[1.0, 2.0, 1.0], price=[1.0, 2.0, 3.0], idle=[4.0, 5.0, 6.0], flag=[True, False, True]
    ),
)

UPDATE_WHOLE_LABELS = Model(
    'update_whole_labels',
    named_spec('update_whole_labels'),
    {dim: ['u', 'v'] for dim in 'abcdef'}
    | _tables('a', ['u', 'v'], most=[3.0, 4.0], cap=[5.0, 6.0])
    | _tables('c', ['u', 'v'], on=[True, True])
    | _tables('d', ['u', 'v'], more=[True, True])
    | _tables('e', ['u', 'v'], share=[30.0, 40.0]),
    determined=False,
)

#: Whole numbers of a variable between bounds that are not.
WHOLE_BOUNDS = Model(
    'whole_bounds',
    named_spec(
        'over_t',
        {
            'parameters': {'least': {'dims': ['t']}, 'most': {'dims': ['t']}},
            'variables': {'x': {'domain': 'integer', 'bounds': {'lower': 'least', 'upper': 'most'}}},
            'objective': {'sense': 'maximize'},
        },
    ),
    {'t': [0, 1, 2]} | _tables('t', [0, 1, 2], least=[0.5, 1.0, 1.5], most=[4.5, 5.0, 6.5]),
)

#: The square of a distance from a parameter, as progressive hedging adds it to each scenario. One parameter is values by position, one a value by label and one a number.
HEDGED = Model(
    'hedged',
    named_spec(
        'over_t',
        {
            'parameters': {'price': {'dims': ['t']}, 'mean': {'dims': ['t']}, 'rho': {'dims': ['t']}},
            'objective': {'expression': 'sum(price * x) + sum(rho / 2 * (x - mean) * (x - mean))'},
        },
    ),
    {'t': [0, 1, 2], 'price': [1.0, 2.0, 3.0], 'mean': {0: 4.0, 1: 5.0, 2: 6.0}, 'rho': 1.5},
)

#: A dimension with a mapping, a bound given by position, and a cost whose column a generator more moves.
GENERATORS_AT_BUSES = Model(
    'generators_at_buses',
    named_spec(
        'data_parity_mapping',
        {
            'parameters': {'price': {'dims': ['b']}},
            'variables': {'y': {'dims': ['b'], 'bounds': {'lower': 0, 'upper': 12}}},
            'constraints': {'k': {'expression': 'y <= sum(x, over=g, by=g[b])'}},
            'objective': {'expression': 'sum(price * y)'},
        },
    ),
    {
        'g': ['a', 'b', 'c'],
        'b': ['n', 's'],
        'g.b': pl.DataFrame({'g': ['a', 'b', 'c'], 'b': ['n', 's', 's']}),
        'p_max': [4.0, 6.0, 7.0],
    }
    | _tables('b', ['n', 's'], price=[0.5, 0.25]),
    determined=False,
)

#: The generators of a bus under a limit: a generator that moves to another bus moves a coefficient to another row.
GENERATORS_UNDER_A_LIMIT = Model(
    'generators_under_a_limit',
    named_spec('data_parity_mapping'),
    {
        'g': ['a', 'b', 'c', 'd'],
        'b': ['n', 's'],
        'g.b': pl.DataFrame({'g': ['a', 'b', 'c', 'd'], 'b': ['n', 'n', 's', 's']}),
    }
    | _tables('g', ['a', 'b', 'c', 'd'], p_max=[9.0, 9.0, 4.0, 4.0]),
    determined=False,
)

#: A row with a square and a linear term, each with a parameter beside it.
SCALED_SQUARE = Model(
    'scaled_square',
    named_spec(
        'over_t',
        {
            'parameters': {'eff': {'dims': ['t']}, 'bend': {'dims': ['t']}, 'most': {'dims': ['t']}},
            'constraints': {'curved': {'dims': ['t'], 'expression': 'eff * x + bend * x * x <= most'}},
            'objective': {'sense': 'maximize'},
        },
    ),
    {'t': [0, 1]} | _tables('t', [0, 1], eff=[1.0, 2.0], bend=[1.0, 0.5], most=[6.0, 9.0]),
)

#: A dimension with members, whose units a label of either may take away.
UNITS_WITH_MEMBERS = Model(
    'units_with_members',
    named_spec(
        'dimension_tables_units',
        {'constraints': {'late': {'dims': ['unit'], 'where': 'unit[period] > 1', 'expression': 'x <= 2'}}},
    ),
    {
        'plant': ['a', 'b'],
        'period': [0, 1],
        'unit': pl.DataFrame({'plant': ['a', 'a', 'b'], 'period': [0, 1, 1]}),
        'cap': pl.DataFrame({'plant': ['a', 'a', 'b'], 'period': [0, 1, 1], 'value': [1.0, 2.0, 3.0]}),
    },
)

#: An alias, and a window over it that a dimension with members lists.
WINDOW_OVER_AN_ALIAS = Model(
    'window_over_an_alias',
    named_spec('dimension_tables_two_roles'),
    {
        'snapshot': [0, 1, 2],
        'cover': pl.DataFrame({'start': [0, 0, 1], 'snapshot': [0, 1, 2]}),
        'cost': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [1.0, 2.0, 4.0]}),
    },
)

#: A missing row that reads the kind its connection has.
MISSING_BY_KIND = Model(
    'missing_by_kind',
    named_spec('missing_over_the_members'),
    {
        'generator': ['g'],
        'bus': ['n', 's', 'w'],
        'kind': ['main', 'spare'],
        'connection': pl.DataFrame({'bus': ['n', 's'], 'generator': ['g', 'g']}),
        'connection.kind': pl.DataFrame({'bus': ['n', 's'], 'generator': ['g', 'g'], 'kind': ['main', 'spare']}),
        'cap': pl.DataFrame({'bus': ['w'], 'generator': ['g'], 'value': [4.0]}),
    },
)

#: A dimension with members over an alias alone, never over the dimension it aliases.
MEMBERS_OVER_AN_ALIAS = Model(
    'members_over_an_alias',
    named_spec('update_members_over_an_alias'),
    {
        'snapshot': [0, 1],
        'plant': ['a', 'b'],
        'cover': pl.DataFrame({'start': [0, 1], 'plant': ['a', 'b']}),
    },
)

#: Conditions on a label itself, under its own name and an alias that alone a parameter is over, where one label has no place among the signed integers.
LABELS_COMPARED = Model(
    'labels_compared',
    named_spec(
        'api_labels_int',
        {
            'dimensions': {'late': {'alias': 'd'}},
            'parameters': {'least': {'dims': ['late']}},
            'variables': {
                'y': {'dims': ['d'], 'where': 'd > 1', 'bounds': {'lower': 1}},
                'z': {'dims': ['late'], 'where': 'late > 1', 'bounds': {'lower': 'least'}},
            },
        },
    ),
    {
        name: table.cast({cs.by_index(0): pl.UInt64})
        for name, table in {
            'd': pl.DataFrame({'d': [0, 1, 2**63]}),
            **_tables('d', [0, 1, 2**63], p=[4.0, 5.0, 6.0]),
            **_tables('late', [0, 1, 2**63], least=[1.0, 2.0, 3.0]),
        }.items()
    },
)

#: A shift by a parameter, which picks the column each row reads.
SHIFTED_BY_A_PARAMETER = Model(
    'shifted_by_a_parameter',
    named_spec(
        'over_g_t',
        {
            'parameters': {'lead': {'dims': ['g'], 'dtype': 'int'}},
            'variables': {'take': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': 10}}},
            'constraints': {
                'link': {'dims': ['g', 't'], 'expression': 'take <= shift(x, along=t, offset=lead, edge=0)'}
            },
            'objective': {'sense': 'maximize', 'expression': 'sum(take) - sum(0.5 * x)'},
        },
    ),
    {'g': ['a', 'b'], 't': [0, 1, 2]} | _tables('g', ['a', 'b'], lead=[1, 0]),
)


#: Every model above, so a model a test shares is one every solver has answered.
MODELS = tuple(model for model in list(globals().values()) if isinstance(model, Model))


# ---------------------------------------------------------------------------
# basis: what tests/test_readers.py shares with its tests of the inside
# ---------------------------------------------------------------------------

BASIS_ONLY: frozenset[Output] = frozenset({'basis'})


# ---------------------------------------------------------------------------
# corpus_parity: what tests/internals/engine/test_engine.py reads
# ---------------------------------------------------------------------------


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


def data_parity_written(tmp_path: Path, spec: Spec) -> Path:
    """*spec* on disk, because the linopy lane only takes a path."""
    path = tmp_path / 'spec.yaml'
    path.write_text(spec.to_yaml())
    return path


DATA_PARITY_MAPPING_SPEC = named_spec('data_parity_mapping')

DATA_PARITY_P_MAX = {'p_max': data_parity_tidy(g=['w', 's'], value=[5.0, 5.0])}
DATA_PARITY_MAP = {'g.b': data_parity_tidy(g=['w', 's'], b=['n', 'e'])}


# ---------------------------------------------------------------------------
# dense_sources: what tests/test_data_parity.py shares with its tests of the inside
# ---------------------------------------------------------------------------

#: 300 by 200, 60,000 rows, enough to take the large-table path.
DENSE_SOURCES_GENERATORS = [f'g{i}' for i in range(300)]
DENSE_SOURCES_HOURS = list(range(200))

DENSE_SOURCES_SPEC = named_spec('dense_sources')


def dense_sources_sources(cap: pl.DataFrame) -> dict[str, object]:
    return {'g': DENSE_SOURCES_GENERATORS, 't': DENSE_SOURCES_HOURS, 'cap': cap}


def dense_sources_dense() -> pl.DataFrame:
    return (
        pl.DataFrame({'g': DENSE_SOURCES_GENERATORS})
        .join(pl.DataFrame({'t': DENSE_SOURCES_HOURS}), how='cross')
        .with_columns(value=1.0)
    )


# ---------------------------------------------------------------------------
# diagnostics: what tests/test_diagnostics.py shares with tests/test_linopy_lane.py
# ---------------------------------------------------------------------------

DIAGNOSTICS_SCALING = named_spec('diagnostics_scaling')

DIAGNOSTICS_SCALING_SOURCES = {
    'unit': ['a', 'b'],
    'small': pl.DataFrame({'unit': ['a', 'b'], 'value': [1.0, 4.0]}),
    'large': pl.DataFrame({'unit': ['a', 'b'], 'value': [1e6, 1e-3]}),
    'cost': pl.DataFrame({'unit': ['a', 'b'], 'value': [2.0, -0.5]}),
}


# ---------------------------------------------------------------------------
# empty_entries: what tests/internals/engine/test_engine.py reads
# ---------------------------------------------------------------------------

EMPTY_ENTRIES_SPEC = named_spec('empty_entries')

EMPTY_ENTRIES_SOURCES = {
    'g': ['a', 'b'],
    'e': [],
    'cap': pl.DataFrame({'g': ['a', 'b'], 'value': [2.0, 3.0]}),
    'size': pl.DataFrame(schema={'e': pl.String, 'value': pl.Float64}),
}


EMPTY_ENTRIES_TABLED_SPEC = named_spec('empty_entries_tabled')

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
#: The patch that declares `active` and `level` on :data:`EMPTY_ENTRIES_TABLED_SPEC`, for those sources.
EMPTY_ENTRIES_EVERYWHERE = {
    'parameters': {'active': {'dims': ['g', 't'], 'dtype': 'bool'}, 'level': {'dims': ['g', 't'], 'missing': 0.0}}
}


# ---------------------------------------------------------------------------
# infeasible_subsystem: what tests/test_readers.py shares with its tests of the inside
# ---------------------------------------------------------------------------

INFEASIBLE_SUBSYSTEM_SHORT = named_spec('infeasible_subsystem_short')

INFEASIBLE_SUBSYSTEM_SOURCES = {
    'snapshot': pl.DataFrame({'snapshot': [0, 1]}),
    'tech': pl.DataFrame({'tech': ['gas', 'wind']}),
    'demand': pl.DataFrame({'snapshot': [0, 1], 'value': [60.0, 200.0]}),
    'cap': pl.DataFrame({'tech': ['gas', 'wind'], 'value': [100.0, 50.0]}),
}


# ---------------------------------------------------------------------------
# lp_text: what tests/test_written_files.py shares with its tests of the inside
# ---------------------------------------------------------------------------


def lp_text_bits(x: float) -> bytes:
    """The bit pattern, so ``-0.0`` and ``0.0`` compare unequal."""
    return struct.pack('<d', x)


# ---------------------------------------------------------------------------
# mps_text: what tests/test_written_files.py shares with its tests of the inside
# ---------------------------------------------------------------------------

MPS_TEXT_DISPATCH_DATA = {
    'generator': pl.DataFrame({'generator': ['wind', 'gas']}),
    'p_max': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [40.0, 200.0]}),
    'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [1.0, 50.0]}),
    'snapshot': pl.DataFrame({'snapshot': [0, 1, 2, 3]}),
    'load': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [80.0, 60.0, 100.0, 45.0]}),
}

#: The MILP fixture as a loaded model — a ``str`` reaching the API is a path.
MPS_TEXT_COMMITMENT = to_spec(COMMITMENT_YAML)

MPS_TEXT_COMMITMENT_DATA = MPS_TEXT_DISPATCH_DATA | {
    'fix_cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [10.0, 300.0]})
}


# ---------------------------------------------------------------------------
# outputs: what tests/internals/answer/test_answer.py shares with its tests of the inside
# ---------------------------------------------------------------------------

OUTPUTS_SCENARIO = sps.EachLabel('scenario')


# ---------------------------------------------------------------------------
# reduced_cost: what tests/test_readers.py shares with its tests of the inside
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


#: The balance written each way round, under each sense: who holds the price may not move its sign.
REDUCED_COST_CASES = [
    pytest.param('minimize', 'sum(p, over=g) >= total', id='min-ge'),
    pytest.param('minimize', 'total <= sum(p, over=g)', id='min-le-reversed'),
    pytest.param('minimize', 'sum(p, over=g) == total', id='min-eq'),
    pytest.param('maximize', 'sum(p, over=g) <= total', id='max-le'),
    pytest.param('maximize', 'total >= sum(p, over=g)', id='max-ge-reversed'),
    pytest.param('maximize', 'total == sum(p, over=g)', id='max-eq'),
]


def reduced_cost_spec(
    sense: str, balance: str, objective: str = 'sum(price * p, over=g)', domain: str = 'continuous'
) -> Spec:
    """The three generators, with the balance and the objective written as given."""
    return named_spec(
        'reduced_cost',
        {'objective': {'sense': sense, 'expression': objective}},
        {'constraints': {'balance': {'expression': balance}}, 'variables': {'p': {'domain': domain}}},
    )


# ---------------------------------------------------------------------------
# resolution_parity: what tests/test_resolution_parity.py shares with its tests of the inside
# ---------------------------------------------------------------------------

#: Where-strings that must build *identically* on both lanes, covering every
#: resolved condition type (see the exhaustiveness test below). The dimension
#: comparisons are always-true: a condition that removes every variable from a
#: constraint row is pinned separately below.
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

#: What each of them is set into ``DISPATCH_SPEC`` with: a bare name and a count
#: test that a row exists, so the names they read are declared sparse.
RESOLUTION_PARITY_SPEC = {'parameters': {'p_max': {'missing': 'absent'}, 'load': {'missing': 'absent'}}}


# ---------------------------------------------------------------------------
# row_reader: what tests/test_readers.py shares with its tests of the inside
# ---------------------------------------------------------------------------

ROW_READER_COMMITMENT = named_spec('row_reader_commitment')

ROW_READER_COMMITMENT_DATA = {
    't': [0, 1],
    'g': ['wind', 'gas'],
    'p_max': pl.DataFrame({'g': ['wind', 'gas'], 'value': [40.0, 200.0]}),
    'load': pl.DataFrame({'t': [0, 1], 'value': [80.0, 60.0]}),
}


# ---------------------------------------------------------------------------
# sink_refusal: what tests/internals/sinks/test_sinks.py uses
# ---------------------------------------------------------------------------


SINK_REFUSAL_SOURCES = {'g': ['a', 'b'], 'cost': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 3.0]})}

#: The same model with a set on it, which HiGHS has no concept of.
SINK_REFUSAL_WITH_A_SET = named_spec(
    'sink_refusal_plain', {'sos': {'pick': {'variable': 'p', 'along': 'g', 'type': 1}}}
)


# ---------------------------------------------------------------------------
# slack: what tests/test_readers.py shares with its tests of the inside
# ---------------------------------------------------------------------------


def slack_spec(rows: dict[str, str], domain: str = 'continuous') -> Spec:
    return named_spec(
        'slack',
        {'constraints': {name: {'dims': [], 'expression': written} for name, written in rows.items()}},
        {'variables': {'x': {'domain': domain}}},
    )


# ---------------------------------------------------------------------------
# solve_over_archive: what tests/internals/sweep/test_solve_over_archive.py archives
# ---------------------------------------------------------------------------

SOLVE_OVER_ARCHIVE_PRICED_AXIS = sps.EachWindow('snapshot', horizon=3, lookahead=3)


# ---------------------------------------------------------------------------
# solver_conformance: what tests/internals/engine/test_solver_conformance.py uses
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


# ---------------------------------------------------------------------------
# start: what tests/internals/sinks/test_start.py uses
# ---------------------------------------------------------------------------


#: One set of numbers over 44 snapshots, so a build over fewer is a subset of it.
START_FULL = busy_sources(list(range(44)))


# ---------------------------------------------------------------------------
# a mixed-integer model starts from values
# ---------------------------------------------------------------------------


def start_knapsack_draws(**capacity: float) -> dict[str, pl.DataFrame]:
    """The knapsack once per draw, its capacity carrying the `draw` column a sweep cuts on."""
    drawn = pl.DataFrame({'draw': list(capacity), 'value': list(capacity.values())})
    return {**KNAPSACK.sources, 'capacity': drawn}


# ---------------------------------------------------------------------------
# timings: what tests/internals/engine/test_timings.py shares with its tests of the inside
# ---------------------------------------------------------------------------


TIMINGS_GROUPED = named_spec('timings_grouped')


# ---------------------------------------------------------------------------
# update: what tests/internals/sinks/test_update.py uses
# ---------------------------------------------------------------------------

UPDATE_GENERATORS = ['wind', 'solar', 'gas']
UPDATE_SNAPSHOTS = [0, 1, 2, 3]
UPDATE_COORDINATES = {'snapshot': UPDATE_SNAPSHOTS, 'generator': UPDATE_GENERATORS}


def update_sources() -> dict[str, pl.DataFrame]:
    """`examples/dispatch.yaml`'s data, small enough to read in a failure."""
    return {
        'p_max': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [100.0, 60.0, 200.0]}),
        'cost': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [1.0, 2.0, 50.0]}),
        'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [40.0, 80.0, 55.0, 95.0]}),
    }


DISPATCHED = named_spec('update_dispatched')


def dispatched_sources() -> dict[str, Any]:
    """Wind at a cost of 1 on n1 and gas at 50 on n2, over three snapshots."""
    return {
        'snapshot': [0, 1, 2],
        'generator': ['wind', 'gas'],
        'node': ['n1', 'n2'],
        'cost': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [1.0, 50.0]}),
        'dispatch': pl.DataFrame(
            {
                'snapshot': [0, 0, 1, 1, 2, 2],
                'generator': ['wind', 'gas', 'wind', 'gas', 'wind', 'gas'],
                'value': [10.0, 2.0, 20.0, 3.0, 5.0, 7.0],
            }
        ),
        'generator.node': pl.DataFrame({'generator': ['wind', 'gas'], 'node': ['n1', 'n2']}),
    }


def evaluate_on_the_spec(expression: str | dict) -> pl.DataFrame:
    """*expression* evaluated on [`DISPATCHED`][] and its sources."""
    return sps.evaluate(DISPATCHED, dispatched_sources(), expression)


# ---------------------------------------------------------------------------
# transport: a four-bus ring, generated
# ---------------------------------------------------------------------------


def transport_data():
    """A four-bus ring plus one chord, feasible with zero flow and cheaper with some."""
    import pandas as pd

    rng = np.random.default_rng(11)
    n_s, n_b, n_g, n_l = 24, 4, 9, 5
    buses = [f'b{i}' for i in range(n_b)]
    gens = pd.DataFrame(
        {
            'generator': [f'g{i}' for i in range(n_g)],
            'bus': [buses[i % n_b] for i in range(n_g)],
            'p_max': rng.uniform(80, 150, n_g).round(3),
            'cost': rng.uniform(5, 100, n_g).round(3),
        }
    )
    pairs = [(buses[i], buses[(i + 1) % n_b]) for i in range(n_b)] + [(buses[0], buses[2])]
    lines = pd.DataFrame(
        {
            'line': [f'l{i}' for i in range(n_l)],
            'from_bus': [a for a, _ in pairs],
            'to_bus': [b for _, b in pairs],
            'cap': rng.uniform(60, 120, n_l).round(3),
        }
    )
    local_cap = gens.groupby('bus')['p_max'].sum().reindex(buses).to_numpy()
    factors = rng.uniform(0.3, 0.8, (n_s, n_b))
    load = pd.DataFrame(
        {
            'snapshot': np.repeat(np.arange(n_s), n_b),
            'bus': buses * n_s,
            'value': (factors * local_cap).round(3).ravel(),
        }
    )
    return gens, lines, load


# ---------------------------------------------------------------------------
# laws: one model, one partly absent variable
# ---------------------------------------------------------------------------


def law_data() -> dict[str, Any]:
    """``gate`` leaves ``y`` absent at ``f=b``; ``w`` is a dense coefficient."""
    return {
        'f': ['a', 'b'],
        't': [0, 1],
        'gate': pl.DataFrame({'f': ['a'], 'value': [True]}),
        'w': pl.DataFrame({'f': ['a', 'b'], 'value': [2.0, 3.0]}),
    }


def law_spec(
    expression: str,
    *,
    dims: list[str],
    objective: str = 'sum(x)',
    also: dict | None = None,
) -> Spec:
    """A model whose only variable content is *expression*, in a binding row.

    Args:
        expression: The constraint the model exists to state.
        dims: The dimensions the row is repeated over.
        objective: What is maximised.
        also: A second named constraint, for the cases that need two rules.
    """
    return named_spec(
        'laws_partly_absent',
        {'constraints': {'c': {'dims': dims, 'expression': expression}, **(also or {})}},
        {'objective': {'expression': objective}},
    )


# ---------------------------------------------------------------------------
# solver vectors: three columns, three rows
# ---------------------------------------------------------------------------

#: Three columns and three rows, every declared row built.
SOLVER_VECTOR_SPEC = named_spec(
    'over_t',
    {
        'parameters': {'load': {'dims': ['t']}},
        'constraints': {'meet': {'dims': ['t'], 'expression': 'x >= load'}},
        'objective': {'expression': 'sum(x, over=t)'},
    },
)

SOLVER_VECTOR_LOAD = {'t': [0, 1, 2], 'load': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 2.0, 3.0]})}


# ---------------------------------------------------------------------------
# expression_reader: what tests/test_readers.py shares with its tests of the inside
# ---------------------------------------------------------------------------

EXPRESSION_READER_SPEC = named_spec(
    'dispatch',
    {
        'expressions': {
            'total_gen': 'sum(p, over=generator)',
            'spend': 'sum(p * cost, over=generator)',
            'answer': '21 * 2',
            'total_cost': 'sum(sum(p * cost, over=generator), over=snapshot)',
            'squared': 'sum(p * p, over=generator)',
            'price': 'dual(balance)',
            'weighted': 'dual(balance) * total_gen',
            'rational': '1 / (1 + total_gen)',
        }
    },
    {
        'constraints': {'balance': {'expression': 'total_gen == load'}},
        'objective': {'expression': 'sum(sum(p * cost, over=generator), over=snapshot)'},
    },
)


def expression_reader_sources() -> dict[str, pl.DataFrame]:
    return {
        'snapshot': [0, 1, 2],
        'generator': ['g1', 'g2'],
        'p_max': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [100.0, 100.0]}),
        'cost': pl.DataFrame({'generator': ['g1', 'g2'], 'value': [10.0, 20.0]}),
        'load': pl.DataFrame({'snapshot': [0, 1, 2], 'value': [50.0, 120.0, 80.0]}),
    }


# ---------------------------------------------------------------------------
# piecewise: the curves, a copy of `mathspec`'s test models, since a test package is not shipped
# ---------------------------------------------------------------------------

NONCONVEX_YAML = (SPECS / 'piecewise_nonconvex.yaml').read_text()


def curve_table(points: dict) -> pl.DataFrame:
    """A per-generator curve ``{(generator, bp): value}`` as the tidy table it is supplied as."""
    return pl.DataFrame(
        {
            'generator': [g for g, _ in points],
            'bp': [k for _, k in points],
            'value': list(points.values()),
        }
    )


# ---------------------------------------------------------------------------
# ports: an int label a mapping carries as a column
# ---------------------------------------------------------------------------

#: A unit's ports, an int `port` carried as a column by a mapping and by two parameters.
PORTS_YAML = SPECS / 'label_types_ports.yaml'


def ports_sources(**replaced: object) -> dict[str, object]:
    """The data of :data:`PORTS_YAML`, with any source replaced by name."""
    return {
        'unit': ['a', 'b'],
        'port': [0, 1],
        'unit.port': pl.DataFrame({'unit': ['a', 'b'], 'port': [0, 1]}),
        'eff': pl.DataFrame({'unit': ['a', 'a', 'b', 'b'], 'port': [0, 1, 0, 1], 'value': [1.0, 1.0, 1.0, 1.0]}),
        'delay': pl.DataFrame({'unit': ['a'], 'port': [1], 'value': [1.0]}),
    } | replaced


# ---------------------------------------------------------------------------
# specs two modules read
# ---------------------------------------------------------------------------

BROADCAST_OBJECTIVE = named_spec('broadcast_objective')
GROUPED_CONSTANT = named_spec('grouped_constant')
BUS_PAIRS = named_spec('bus_pairs')

#: One row, ``a * x >= 0.001``, whose coefficient the data sets.
ONE_COEFFICIENT_ROW = named_spec(
    'scalar',
    {
        'parameters': {'a': {'dims': []}},
        'variables': {'x': {'bounds': {'upper': None}}},
        'constraints': {'c': {'dims': [], 'expression': 'a * x >= 0.001'}},
    },
)

#: One square term in the objective, ``a * x * x - x``, whose coefficient the data sets.
ONE_COEFFICIENT_SQUARE = named_spec(
    'scalar', {'parameters': {'a': {'dims': []}}, 'objective': {'expression': 'a * x * x - x'}}
)

MULTI_STORE = named_spec('multi_store')
SCALAR_ROW = named_spec('scalar_row')
DIVISOR = named_spec('divisor')
CAPPED_COST = named_spec('capped_cost')
