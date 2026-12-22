"""Re-solving one built model with new numbers: an update answers what a fresh build answers, on a kept solver or not.

`metrics().solver_instances` says which; the one case that is a build alone is in ``tests/test_update.py``.
"""

from __future__ import annotations

import gc
import sys
import weakref
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import polars as pl
import pytest
from mathspec import override, to_spec
from polars.testing import assert_frame_equal

import specsolve as sps
from specsolve import _api, _encoding, _sources
from specsolve import _sinks as sinks
from specsolve._engine import assembly
from specsolve._names import InternalColumn
from specsolve._sinks import SOLVERS
from specsolve._sinks.highs import Highs
from specsolve._sinks.solver import Basis, Solver
from tests.helpers import named_spec, port_sources
from tests.models import (
    BUSY_DISPATCH,
    BUSY_GENERATORS,
    BUSY_SNAPSHOTS,
    DISPATCH_YAML,
    KNAPSACK,
    QUADRATIC_ROW,
    RESHAPING,
    SIMPLEX_ITERATIONS,
    UPDATE_COORDINATES,
    UPDATE_GENERATORS,
    UPDATE_PLANTS,
    UPDATE_ROLE_GENERATORS,
    UPDATE_SNAPSHOTS,
    UPDATE_ZONES,
    update_reaching,
    update_sources,
)

if TYPE_CHECKING:
    from pathlib import Path


UPDATE_REACH = named_spec('update_reach')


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


UPDATE_ROLES = named_spec('update_roles')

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
UPDATE_PER_ROW = named_spec(
    'update_roles', {'constraints': {'limit': {'dims': ['generator'], 'expression': 'eff * p <= cap'}}}
)


def _load(*values: float) -> dict[str, pl.DataFrame]:
    return {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': list(values)})}


def _roles(**values: list[float]) -> dict[str, pl.DataFrame]:
    """`UPDATE_ROLE_DATA`'s tables with new numbers at the coordinates they had."""
    return {name: UPDATE_ROLE_DATA[name].with_columns(pl.Series('value', value)) for name, value in values.items()}


def _by_generator(name: str, *values: float) -> dict[str, pl.DataFrame]:
    return {name: pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': list(values)})}


def _reach(north: str, south: str, a: float = 1.0) -> dict[str, pl.DataFrame]:
    """The plants each zone is reached by, one letter each, every coefficient 1 but `a`'s in the north."""
    served = [('north', p, a if p == 'a' else 1.0) for p in north] + [('south', p, 1.0) for p in south]
    return {'reach': update_reaching(*served)}


#: The dispatch model with `gas` alone derated: `derate` is `missing: 1`, so `where: derate` caps only the labels given.
DERATED = {
    'parameters': {'derate': {'dims': ['generator'], 'missing': 1}},
    'constraints': {
        'derated': {
            'dims': ['snapshot', 'generator'],
            'where': 'derate',
            'expression': 'p <= derate * p_max',
        }
    },
}


def _case(model: str, dispatch_yaml: Path) -> tuple[Any, dict[str, Any]]:
    """The rung's model and the sources that build it, labels included."""
    dispatch = update_sources() | UPDATE_COORDINATES
    if model == 'derated':
        spec = override(to_spec(dispatch_yaml), [DERATED])
        return spec, dispatch | {'derate': pl.DataFrame({'generator': ['gas'], 'value': [0.5]})}
    return {
        'dispatch': (dispatch_yaml, dispatch),
        'reach': (UPDATE_REACH, update_reach_sources()),
        'knapsack': KNAPSACK.inputs,
    }[model]


#: Each rung of the update contract: the model it moves, what changes, and whether the loaded solver may be kept.
#: `derate` is `missing: 1` with a row for `gas` alone, so `where: derate` caps only `gas`, after the update too. A
#: coefficient at 0.8 leaves `a` alone cheapest in the north: at 0.5 it would tie `b`, and a warm solve and a cold one
#: may stop at either optimum.
RUNGS = [
    pytest.param('dispatch', _load(10.0, 20.0, 30.0, 40.0), True, id='constant'),
    pytest.param('dispatch', _by_generator('cost', 9.0, 2.0, 1.0), True, id='objective'),
    pytest.param('dispatch', _by_generator('p_max', 80.0, 70.0, 90.0), True, id='bounds'),
    pytest.param('derated', _load(41.0, 81.0, 56.0, 96.0), True, id='a filled parameter keeps its coordinates'),
    pytest.param('reach', {'levy': pl.DataFrame({'value': [500.0]})}, True, id='objective constant'),
    pytest.param('reach', _reach('ab', 'cd', a=0.8), True, id='a coefficient moved'),
    pytest.param('reach', _reach('cd', 'ab'), False, id='a coefficient changed column'),
    pytest.param('knapsack', {'capacity': pl.DataFrame({'value': [9.0]})}, True, id='integer'),
]


#: A Benders master whose cut rows come before `z_floor`'s, so a cut added lands before HiGHS's last row.
FLOORED_MASTER = named_spec(
    'update_benders_master', {'constraints': {'z_floor': {'dims': ['generator'], 'expression': 'cap + theta >= 1'}}}
)
FLOORED_MASTER_FIRST = {
    'invest': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [90.0, 30.0]}),
    'generator': ['wind', 'gas'],
}


def _floored_master_cuts(n: int, steeper: float = 0.0) -> dict[str, object]:
    """*n* optimality cuts, each slope *steeper* below where it starts."""
    return {
        'cut': list(range(n)),
        'cut_const': pl.DataFrame({'cut': list(range(n)), 'value': [400.0 + 150.0 * i for i in range(n)]}),
        'cut_slope': pl.DataFrame(
            {
                'cut': [i for i in range(n) for _ in range(2)],
                'generator': ['wind', 'gas'] * n,
                'value': [-5.0 + i - steeper for i in range(n) for _ in range(2)],
            }
        ),
    }


def _every_reach(moved: int) -> dict[str, pl.DataFrame]:
    """`update_reach` with five zones each reached by six plants, 30 coefficients, the first *moved* of them scaled."""
    zones, plants = [f'z{i}' for i in range(5)], [f'p{j}' for j in range(6)]
    served = [
        (z, p, (0.5 + 0.1 * (i + j)) * (1.2 if 6 * i + j < moved else 1.0))
        for i, z in enumerate(zones)
        for j, p in enumerate(plants)
    ]
    return {
        'zone': pl.DataFrame({'zone': zones}),
        'plant': pl.DataFrame({'plant': plants}),
        'reach': update_reaching(*served),
        'cost': pl.DataFrame({'plant': plants, 'value': [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}),
        'demand': pl.DataFrame({'zone': zones, 'value': [60.0, 30.0, 45.0, 20.0, 50.0]}),
        'levy': pl.DataFrame({'value': [5.0]}),
    }


def _answer(result: Any, variables: list[str]) -> tuple[float, list[list[tuple[Any, ...]]]]:
    return result.objective, [result.primal(name).rows() for name in variables]


#: The scalings applied in turn to a port's own data. **1.0 first** pins determinism: two builds
#: of one model have to hash alike or no driver takes the fast path. Then two
#: scalings, each updated off the state the last one left.
SCALINGS = [1.0, 1.25, 0.8]

#: `tsp_mtz` is not rescaled: gr17's branch-and-bound is seconds a solve and a
#: rescaling takes three of them per model, which is a third of the suite's runtime
#: for one port. The other three discrete ports reach the same paths in a tenth
#: of the time.
TOO_SLOW_TO_RESCALE = {'tsp_mtz'}

#: `transport_modes` prices two of its eleven connections at 12 — `d1_c1_road`
#: and `d2_c2_rail` — so once a scaling moves the stocks the optimum is reached
#: at more than one vertex, and which one a solve lands on is a simplex route
#: rather than an answer, so its primal values are not compared. Book data, so
#: the tie is not ours to perturb away.
ALTERNATE_OPTIMA = {'transport_modes'}

#: Constraints whose prices the rescaling compares for layout but not for numbers.
#: An investment optimum sits on a kink of the piecewise-linear value of
#: capacity — the marginal MW is worth more than capex on one side of a load
#: level and less on the other — so how the capacity rent splits across the
#: snapshots binding there is a free dual ray, and a warm-started re-solve
#: legitimately lands on a different split than a cold one. The objective, the
#: layouts and every other price (`balance`, whose degeneracy would move the
#: objective) stay exact.
NONUNIQUE_PRICES: dict[str, set[str]] = {'multi_period': {'within_cap'}}


def _declared(given: dict[str, Any], program: Any) -> dict[str, Any]:
    """*given* less the names the model never declares, which `update` refuses and `build` ignores."""
    return {name: value for name, value in given.items() if name in _sources.attachable(program)}


def _scaled(given: dict[str, Any], by: float) -> dict[str, Any]:
    """*given* with every dimensioned real-valued table scaled, and nothing else.

    Dimensioned, because a **scalar** in this corpus is as often a formulation
    constant as a quantity — `tsp_mtz`'s ``n`` is the Miller-Tucker-Zemlin
    bound — and scaling one of those writes a different *model* rather than
    different numbers for the same one. Real-valued for the same reason: an
    integer index or a label is structure.
    """
    scalable = pl.col('value') * by
    return {
        name: value.with_columns(scalable)
        if isinstance(value, pl.DataFrame) and value.schema.get('value') == pl.Float64 and len(value.columns) > 1
        else value
        for name, value in given.items()
    }


def _prices(result: Any, program: Any) -> dict[str, pl.DataFrame] | None:
    """Every constraint's prices, or ``None`` where this answer carries none."""
    try:
        return {name: result.dual(name) for name in program.constraints}
    except sps.errors.SpecsolveError:
        return None


def _alike_by_coordinate(got: pl.DataFrame, want: pl.DataFrame, *, values: bool, where: str) -> None:
    """*got* is *want*'s table: same coordinates in the same order, same numbers."""
    assert got.drop('value').equals(want.drop('value')), f'{where}: came back keyed or ordered differently'
    if values:
        assert got['value'].to_list() == pytest.approx(want['value'].to_list()), f'{where}: different numbers'


@pytest.fixture
def update_model():
    """The example dispatch on its own data, built and open for the test's duration."""
    with sps.build(DISPATCH_YAML, update_sources() | UPDATE_COORDINATES) as model:
        yield model


class Rung(NamedTuple):
    """One row of the update table: which model, what changes, what may be kept."""

    model: str
    change: dict[str, pl.DataFrame]
    keeps_the_solver: bool
    #: Rows or columns go or come, which a solver that reshapes takes in place.
    reshaped: bool = False


def _rung_case(rung: Rung, dispatch_yaml: Any) -> tuple[Any, dict[str, Any]]:
    """The rung's model and the sources that build it, labels included."""
    return {
        'dispatch': lambda: (dispatch_yaml, update_sources() | UPDATE_COORDINATES),
        'reach': lambda: (UPDATE_REACH, update_reach_sources()),
        'knapsack': lambda: KNAPSACK.inputs,
    }[rung.model]()


#: Each rung of the update contract (``Model.update``) as a `Rung`: the model it moves, what changes, and whether
#: the loaded solver may be kept. `p_max` appears twice: it gates ``where: p_max > 0`` *and* bounds the variable, so
#: whether it is structural depends on its values. The `reach` rungs move the objective constant, a coefficient, a
#: coefficient's column and a coefficient's row, and each changes the answer.
ENTRY_RUNGS = [
    pytest.param(
        Rung(
            'dispatch', {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [10.0, 20.0, 30.0, 40.0]})}, True
        ),
        id='constant',
    ),
    pytest.param(
        Rung('dispatch', {'cost': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [9.0, 2.0, 1.0]})}, True),
        id='objective',
    ),
    pytest.param(
        Rung('dispatch', {'p_max': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [80.0, 70.0, 90.0]})}, True),
        id='bounds',
    ),
    pytest.param(
        Rung(
            'dispatch',
            {'p_max': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [100.0, 60.0, 0.0]})},
            False,
            reshaped=True,
        ),
        id='condition',
    ),
    pytest.param(Rung('reach', {'levy': pl.DataFrame({'value': [500.0]})}, True), id='objective constant'),
    pytest.param(
        Rung(
            'reach',
            {
                'reach': update_reaching(
                    ('north', 'a', 0.8), ('north', 'b', 1.0), ('south', 'c', 1.0), ('south', 'd', 1.0)
                )
            },
            True,
        ),
        id='a coefficient moved',
    ),
    pytest.param(
        Rung(
            'reach',
            {
                'reach': update_reaching(
                    ('north', 'c', 1.0), ('north', 'd', 1.0), ('south', 'a', 1.0), ('south', 'b', 1.0)
                )
            },
            False,
        ),
        id='a coefficient changed column',
    ),
    pytest.param(
        Rung(
            'reach',
            {
                'reach': update_reaching(
                    ('north', 'a', 1.0), ('south', 'b', 1.0), ('south', 'c', 1.0), ('south', 'd', 1.0)
                )
            },
            False,
        ),
        id='a coefficient changed row',
    ),
    pytest.param(Rung('knapsack', {'capacity': pl.DataFrame({'value': [9.0]})}, True), id='integer'),
]


def _priced(program: Any) -> list[str]:
    """The constraints an answer carries prices for — none, where a variable is discrete."""
    if any(v.domain != 'continuous' for v in program.variables.values()):
        return []
    return list(program.constraints)


def _fleet_cap() -> pl.DataFrame:
    return pl.DataFrame({'generator': ['a', 'b'], 'value': [10.0, 10.0]})


def _labels_as_an_iterator() -> dict[str, Any]:
    return UPDATE_ROLE_DATA | {'generator': iter(['a', 'b']), 'cap': _fleet_cap()}


def _cap_as_a_record_batch_reader() -> dict[str, Any]:
    pa = pytest.importorskip('pyarrow')
    table = _fleet_cap().to_arrow()
    return UPDATE_ROLE_DATA | {'cap': pa.RecordBatchReader.from_batches(table.schema, table.to_batches())}


#: The option name each sink gives a time limit; `solver_options` is forwarded
#: verbatim.
LIMITS = {'highs': 'time_limit', 'gurobi': 'TimeLimit', 'xpress': 'timelimit'}


@pytest.fixture
def spliced(monkeypatch) -> list[bool]:
    """One entry per update that read new numbers onto the standing build rather than building again."""
    real = assembly.Assembly.splice
    took: list[bool] = []
    monkeypatch.setattr(assembly.Assembly, 'splice', lambda *args: took.append(True) or real(*args))
    return took


def _same_tables(got: Any, want: Any) -> None:
    """Two sets of sink tables hold the same model: every table alike, a sum in another order alike to its last bits."""
    for table in ('cols', 'rows', 'matrix', 'qmatrix', 'quad', 'sos'):
        assert_frame_equal(getattr(got, table), getattr(want, table), rel_tol=1e-12, abs_tol=0.0)
    assert_frame_equal(got.obj.sort(InternalColumn.COL), want.obj.sort(InternalColumn.COL), rel_tol=1e-12, abs_tol=0.0)
    assert (got.row_starts == want.row_starts).all(), 'the matrix rows start elsewhere'
    assert (got.column_count, got.row_count) == (want.column_count, want.row_count), 'another shape'
    assert got.objective_constant == pytest.approx(want.objective_constant, rel=1e-12), 'another constant'


#: Where a coefficient changes, the loaded solver still loads again: it takes its matrix whole.
COEFFICIENT = 'sum(eff * p, over=generator) >= demand'

IDLE = named_spec('update_idle')

#: `on` is false at every generator, so `used` is 0 and `unmet` is built with no variable: `0 <= floor`.
NO_VARIABLE_LEFT = named_spec(
    'over_g',
    {
        'parameters': {'floor': {'dims': ['g']}, 'on': {'dims': ['g'], 'dtype': 'bool'}},
        'expressions': {
            'used': {'dims': ['g'], 'cases': {'running': {'when': 'on', 'expression': 'x'}}, 'otherwise': '0'}
        },
        'constraints': {'unmet': {'dims': ['g'], 'expression': 'used <= floor'}},
    },
)


def _by_g(**values: Any) -> dict[str, Any]:
    """Tables over `g` = a, b, each holding one value at both."""
    return {'g': ['a', 'b']} | {
        name: pl.DataFrame({'g': ['a', 'b'], 'value': value if isinstance(value, list) else [value] * 2})
        for name, value in values.items()
    }


def _same_diagnostics(model: Any, reference: Any, where: str) -> None:
    """Two models report the same shape and the same ranges, an entry at a time in build order."""
    shapes = [(m.columns, m.rows, m.nonzeros) for m in (model.metrics(), reference.metrics())]
    assert shapes[0] == shapes[1], f'{where}: another shape'
    got, want = model.diagnostics(), reference.diagnostics()
    for table in ('omissions', 'sparse_parameters', 'coefficient_range', 'bound_range', 'constant_range'):
        assert_frame_equal(getattr(got, table), getattr(want, table), rel_tol=1e-12, abs_tol=0.0)
    assert got.objective_range == pytest.approx(want.objective_range, rel=1e-12), f'{where}: another objective range'


def _no_variable_data(floor: float) -> dict[str, object]:
    labels = ['a', 'b']
    return {
        'g': labels,
        'on': pl.DataFrame({'g': labels, 'value': [False, False]}),
        'floor': pl.DataFrame({'g': labels, 'value': [floor] * 2}),
    }


#: A variable whose coefficient a `cases:` condition picks: 2 where `flag`
#: holds, 1 elsewhere.
CASES_ON_A_VARIABLE = named_spec(
    'over_t',
    {
        'parameters': {'flag': {'dims': ['t'], 'dtype': 'bool'}},
        'expressions': {
            'scaled': {
                'dims': ['t'],
                'cases': {'flagged': {'when': 'flag', 'expression': '2 * x'}},
                'otherwise': 'x',
            }
        },
        'constraints': {'under': {'dims': ['t'], 'expression': 'scaled <= 10'}},
        'objective': {'sense': 'maximize'},
    },
)

#: A shift whose offset is a parameter, so `lead` picks which column each row reads.
SHIFT_BY_A_PARAMETER = named_spec(
    'over_g_t',
    {
        'parameters': {'lead': {'dims': ['g'], 'dtype': 'int'}},
        'variables': {'take': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {'link': {'dims': ['g', 't'], 'expression': 'take <= shift(x, along=t, offset=lead, edge=0)'}},
        'objective': {'sense': 'maximize', 'expression': 'sum(take) - sum(x)'},
    },
)

#: `on` is 1 at every generator, so the data settles every atom of it true and the build drops it.
FLAGGED = {
    'a constraint where': {
        'constraints': {'floor': {'dims': ['generator'], 'where': 'on > 0', 'expression': 'p >= 1'}}
    },
    'a cases condition in the objective': {
        'expressions': {
            'charge': {
                'dims': ['generator'],
                'cases': {'cheap': {'when': 'on > 0', 'expression': 'price'}},
                'otherwise': '3 * price',
            }
        },
        'objective': {'expression': 'sum(p * charge)'},
    },
}


#: The busy dispatch with a column per snapshot and generator where `avail`, a
#: cap row per generator where `gate`, and an integer column per generator where
#: `open`, which a row holds to 1.5 and so to 1 where whole: one update can drop
#: or add rows, columns, or make the model discrete.
RESHAPED = override(
    BUSY_DISPATCH.spec,
    [
        {
            'parameters': {
                'avail': {'dims': ['snapshot', 'generator'], 'dtype': 'bool'},
                'gate': {'dims': ['generator'], 'dtype': 'bool'},
                'cap': {'dims': ['generator']},
                'share': {'dims': ['generator']},
                'open': {'dims': ['generator'], 'dtype': 'bool'},
            },
            'variables': {
                'p': {'where': 'avail'},
                'on': {
                    'dims': ['generator'],
                    'where': 'open',
                    'domain': 'integer',
                    'bounds': {'lower': 0, 'upper': 3},
                },
            },
            'constraints': {
                'capped': {
                    'dims': ['generator'],
                    'where': 'gate',
                    'expression': 'sum(share * p, over=snapshot) <= cap',
                },
                'whole': {'dims': ['generator'], 'where': 'open', 'expression': '2 * on <= 3'},
            },
            'objective': {'expression': 'sum(p * cost) - sum(on)'},
        }
    ],
)

#: Every third snapshot without `g0`.
SHORT_OF_G0 = frozenset((s, 'g0') for s in range(0, len(BUSY_SNAPSHOTS), 3))


def _reshaped(
    off: frozenset[tuple[int, str]] = SHORT_OF_G0,
    gates: tuple[str, ...] = ('g0', 'g1', 'g2'),
    opened: tuple[str, ...] = (),
) -> dict[str, pl.DataFrame]:
    """[`RESHAPED`][]'s conditions: no column at *off*, a cap row at *gates*, an integer column at *opened*; `g0`'s and `g1`'s caps bind."""
    return {
        'avail': pl.DataFrame(
            {
                'snapshot': [s for s in BUSY_SNAPSHOTS for _ in BUSY_GENERATORS],
                'generator': BUSY_GENERATORS * len(BUSY_SNAPSHOTS),
                'value': [(s, g) not in off for s in BUSY_SNAPSHOTS for g in BUSY_GENERATORS],
            }
        ),
        'gate': pl.DataFrame({'generator': BUSY_GENERATORS, 'value': [g in gates for g in BUSY_GENERATORS]}),
        'open': pl.DataFrame({'generator': BUSY_GENERATORS, 'value': [g in opened for g in BUSY_GENERATORS]}),
    }


#: The numbers [`RESHAPED`][] reads beside its conditions, which no update changes.
RESHAPED_NUMBERS = BUSY_DISPATCH.sources | {
    'cap': pl.DataFrame({'generator': BUSY_GENERATORS, 'value': [300.0, 300.0, 6000.0, 1e4, 1e4, 1e4]}),
    'share': pl.DataFrame({'generator': BUSY_GENERATORS, 'value': [1.0] * len(BUSY_GENERATORS)}),
}


def _spread(numbers: dict[str, pl.DataFrame], by: float) -> dict[str, pl.DataFrame]:
    """*numbers*' costs, bounds, constants and cap coefficients moved, each by its own factor, so a number pushed to another index moves the answer."""
    spread = 1.0 + by * (pl.int_range(pl.len()) % 7) / 10
    return {name: numbers[name].with_columns(pl.col('value') * spread) for name in ('cost', 'p_max', 'load', 'share')}


#: Every column a generator other than `g0` and `g1` has, so dropping both leaves the model feasible.
SHORT_OF_G0_AND_G1 = frozenset((s, g) for s in range(0, len(BUSY_SNAPSHOTS), 3) for g in ('g0', 'g1'))


def _reshape_tables(spec: Any) -> Any:
    """The sink tables of *spec*, which reads no data, outliving its build."""
    with sps.build(spec, {}) as built:
        return built._built.tables


def _reach_tables(spec: Any) -> Any:
    with sps.build(spec, update_reach_sources()) as built:
        return built._built.tables


def _hashes(monkeypatch) -> list[int]:
    """A counter of every ask for a digest, from however many objects ask.

    A plain property in place of the `cached_property`, so one object asked
    twice counts twice. Each count below is one object asked once.
    """
    from specsolve._sinks.tables import SinkTables

    taken: list[int] = []
    real = SinkTables.structure.func
    monkeypatch.setattr(
        SinkTables,
        'structure',
        property(lambda self: (taken.append(1), real(self))[1]),
    )
    return taken


def _moved(given: Any) -> Any | None:
    """*given* with every number moved, keeping its sign, or ``None`` where it holds no number to move."""
    if isinstance(given, float):
        return given * 1.5
    if not isinstance(given, pl.DataFrame) or 'value' not in given.columns:
        return None
    dtype = given.schema['value']
    if dtype.is_float():
        return given.with_columns(pl.col('value') * 1.5)
    return given.with_columns(pl.col('value') * 2) if dtype.is_integer() else None


def _first_difference(got: Any, expected: Any, path: Path) -> str | None:
    """The first line where the files *got* and *expected* write part, or ``None`` where they write the same file."""
    got.write(path / 'got.lp')
    expected.write(path / 'expected.lp')
    lines = [(path / name).read_text().splitlines() for name in ('got.lp', 'expected.lp')]
    for number, (a, b) in enumerate(zip(*lines, strict=False), start=1):
        if a != b:
            return f'line {number}: {a!r}, a fresh build writes {b!r}'
    return None if len(lines[0]) == len(lines[1]) else f'{len(lines[0])} lines, a fresh build writes {len(lines[1])}'


class TestContract:
    class TestAnUpdateAnswersWhatAFreshBuildAnswers:
        @pytest.mark.parametrize(('model_name', 'change', 'keeps'), RUNGS)
        def test_an_update_answers_what_a_fresh_build_answers_and_its_undoing_the_first(
            self, model_name, change, keeps, solver_name
        ):
            """The fast path is taken exactly when the structure stayed the same, and the way back restores every number."""
            spec, given = _case(model_name, DISPATCH_YAML)
            program = to_spec(spec).program
            priced = (
                [] if any(v.domain != 'continuous' for v in program.variables.values()) else list(program.constraints)
            )
            with (
                sps.solve(spec, {**given, **change}, solver_name=solver_name) as reference,
                sps.build(spec, given) as model,
            ):
                first = _answer(model.solve(solver_name=solver_name), list(program.variables))
                updated = model.update(change).solve(solver_name=solver_name)
                assert model.metrics().solves == 2, 'both solves are counted whichever path each took'
                assert model.metrics().solver_instances == (1 if keeps else 2), (
                    'an update that keeps every solver index pushes values; one that moves one loads the model again'
                )
                assert updated.objective == pytest.approx(reference.objective), 'the update reached a different optimum'
                for name in program.variables:
                    assert updated.primal(name).equals(reference.primal(name)), f"'{name}' came back keyed differently"
                for name in priced:
                    assert updated.dual(name).equals(reference.dual(name)), f"'{name}' came back priced differently"

                back = model.update({name: given[name] for name in change}).solve(solver_name=solver_name)
                assert _answer(updated, list(program.variables)) != first, (
                    'the rung moves the answer, or back proves nothing'
                )
                assert _answer(back, list(program.variables)) == first, (
                    'the solver kept a number the second update took back'
                )

        def test_each_answer_of_a_repeated_update_is_its_own(self, update_model):
            """A result owns its read-back, so an update leaves an earlier answer reading the build it solved."""
            before = update_model.solve()
            kept = before.primal('p')
            after = update_model.update(_load(20.0, 20.0, 20.0, 20.0)).solve()
            assert after.objective != before.objective, 'another load moves the optimum, so the answers differ'
            assert before.primal('p').equals(kept), 'the old result still reads, and reads its own build'
            before.close()
            assert after.primal('p').height > 0, 'closing a result never touches a sibling'

        def test_a_update_walk_answers_what_a_fresh_build_answers(self, port):
            """The oracle again, over ported models, three updates deep."""
            if port['name'] in TOO_SLOW_TO_RESCALE:
                pytest.skip(f'{port["name"]} is too slow to rescale — see TOO_SLOW_TO_RESCALE')

            program = to_spec(port['spec']).expand().program
            given = _declared(port_sources(port['name']), program)

            with sps.build(to_spec(port['spec']).expand(), given) as model:
                model.solve()
                for step, factor in enumerate(SCALINGS):
                    change = _scaled(given, factor)
                    where = f'{port["name"]} x{factor}'
                    with sps.solve(to_spec(port['spec']).expand(), change) as reference:
                        got = model.update(change).solve(start=None)

                        assert got.termination_condition == reference.termination_condition, (
                            f'{where}: terminated differently'
                        )
                        assert got.has_primal == reference.has_primal, f'{where}: one left values and the other did not'
                        if reference.has_primal:
                            assert got.objective == pytest.approx(reference.objective), f'{where}: a different optimum'
                            wanted = _prices(reference, program)
                            assert (_prices(got, program) is None) == (wanted is None), (
                                f'{where}: one is priced and one is not'
                            )
                            unique = port['name'] not in ALTERNATE_OPTIMA
                            for name in program.variables:
                                _alike_by_coordinate(
                                    got.primal(name),
                                    reference.primal(name),
                                    values=wanted is not None and unique,
                                    where=f'{where} {name}',
                                )
                            for name in wanted or {}:
                                exact = name not in NONUNIQUE_PRICES.get(port['name'], set())
                                _alike_by_coordinate(
                                    got.dual(name), wanted[name], values=exact, where=f'{where} {name} price'
                                )

                    if not step:
                        assert model.metrics().solver_instances == 1, (
                            'the same numbers updated have to hash alike, or no driver ever takes the fast path'
                        )

        @pytest.mark.parametrize('rung', ENTRY_RUNGS)
        def test_a_update_answers_what_a_fresh_build_answers(self, rung, solver_name):
            """The oracle, over every entry and every sink that can stay loaded: the reference build is the truth."""
            spec, given = _rung_case(rung, DISPATCH_YAML)
            program = to_spec(spec).program
            with (
                sps.solve(spec, {**given, **rung.change}, solver_name=solver_name) as reference,
                sps.build(spec, given) as model,
            ):
                model.solve(solver_name=solver_name)
                updated = model.update(rung.change).solve(solver_name=solver_name)

                assert updated.objective == pytest.approx(reference.objective), 'the update reached a different optimum'
                for name in program.variables:
                    assert updated.primal(name).equals(reference.primal(name)), (
                        f"'{name}' came back keyed or ordered differently"
                    )
                for name in _priced(program):
                    assert updated.dual(name).equals(reference.dual(name)), f"'{name}' came back priced differently"

        @pytest.mark.parametrize('rung', [rung for rung in ENTRY_RUNGS if rung.values[0].keeps_the_solver])
        def test_an_update_and_its_undoing_answer_on_one_loaded_solver(self, rung, solver_name):
            """There and back: the second update restores the numbers the model was loaded with."""
            spec, given = _rung_case(rung, DISPATCH_YAML)
            variables = list(to_spec(spec).program.variables)

            def answer(result: Any) -> tuple[float, list[list[tuple[Any, ...]]]]:
                return result.objective, [result.primal(name).rows() for name in variables]

            with sps.build(spec, given) as model:
                first = answer(model.solve(solver_name=solver_name))
                moved = answer(model.update(rung.change).solve(solver_name=solver_name))
                back = answer(model.update({name: given[name] for name in rung.change}).solve(solver_name=solver_name))

                assert moved != first, 'the rung has to move the answer, or the way back proves nothing'
                assert back == first, 'the solver kept a number the second update took back'
                assert model.metrics().solver_instances == 1, (
                    'each update moved only numbers, so the solver stayed loaded'
                )

    class TestWhatAnUpdateTakesAndRefuses:
        @pytest.mark.parametrize(
            ('change', 'refusal'),
            [
                pytest.param({'p_maxx': 1}, 'p_maxx', id='a-source-the-model-does-not-declare'),
                pytest.param(
                    {'snapshot': [0, 1, 2]}, "parameter 'load' has value", id='a-label-an-unchanged-source-names'
                ),
                pytest.param(
                    {'snapshot': [0, 1], 'load': pl.DataFrame({'snapshot': [0, 1], 'value': [5.0, 6.0]})},
                    None,
                    id='a-dimensions-labels-update-as-a-source',
                ),
            ],
        )
        def test_an_update_names_what_changed_and_is_held_to_it(self, update_model, change, refusal):
            """A name nothing reads is the one failure a driver cannot see, and a dimension's labels are a source."""
            if refusal is not None:
                with pytest.raises(sps.errors.DataError, match=refusal):
                    update_model.update(change)
            else:
                assert update_model.update(change).solve().primal('p').height > 0

        def test_after_an_update_that_cannot_build_nothing_half_built_is_handed_over(self, update_model):
            update_model.solve()
            with pytest.raises(sps.errors.DataError):
                update_model.update({'load': pl.DataFrame({'snapshot': [0, 0, 1], 'value': [1.0, 2.0, 3.0]})})
            with pytest.raises(sps.errors.SpecsolveError, match='no built model to hand over'):
                update_model.solve()

        def test_an_update_refuses_a_divisor_falling_to_zero_in_a_fresh_builds_words(self):
            """`p / eff` read again on the old indices still refuses a zero divisor."""
            spec = override(
                UPDATE_ROLES, [{'constraints': {'meet': {'expression': 'sum(p / eff, over=generator) >= demand'}}}]
            )
            with pytest.raises(sps.errors.DataError, match='eff') as fresh:
                sps.build(spec, UPDATE_ROLE_DATA | _roles(eff=[0.0, 2.0]))
            with sps.build(spec, UPDATE_ROLE_DATA) as model, pytest.raises(sps.errors.DataError) as updated:
                model.update(_roles(eff=[0.0, 2.0]))
            assert str(updated.value) == str(fresh.value)

        def test_a_update_may_be_repeated_and_each_answer_is_its_own(self, update_model):
            """The loop `update` exists for: attach, solve, read, attach again."""
            served = []
            for scale in (0.5, 1.0, 1.5):
                load = pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [40.0 * scale] * len(UPDATE_SNAPSHOTS)})
                served.append(update_model.update({'load': load}).solve().primal('p')['value'].sum())

            assert served == sorted(served), f'{served} — more load must dispatch more power'
            assert update_model.metrics().solver_instances == 1, 'a scaled constant moves no solver index'

        def test_a_result_from_before_a_update_keeps_reading(self, update_model):
            """A result owns its read-back, so nothing done to the model expires it."""
            before = update_model.solve()
            kept = before.primal('p')
            prices = before.dual('power_balance')

            after = update_model.update(
                {'cost': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [3.0, 1.0, 2.0]})}
            ).solve()

            assert after.objective != before.objective, 'reordered costs move the optimum, so the two answers differ'
            assert before.primal('p').equals(kept), 'the old result still reads, and reads its own build'
            assert before.dual('power_balance').equals(prices), 'its duals too'

        def test_closing_a_result_never_touches_the_model(self, update_model):
            """`close` releases what the result holds, never the model or the solver, so a sibling result keeps reading."""
            first = update_model.solve()
            sibling = update_model.solve()
            first.close()

            assert sibling.primal('p').height > 0, 'a sibling holds its own read-back'
            assert update_model.solve().primal('p').height > 0, 'the model is still there to solve'

        @pytest.mark.parametrize(
            ('call', 'unknown'),
            [
                pytest.param(lambda model: model.update({'p_maxx': 1}), 'p_maxx', id='sources'),
                pytest.param(lambda model: model.update({'snapshots': [0]}), 'snapshots', id='labels'),
            ],
        )
        def test_a_update_refuses_a_name_the_model_does_not_declare(self, update_model, call, unknown):
            """An update names what changed, so a name nothing reads is the one failure a driver cannot see."""
            with pytest.raises(sps.errors.DataError, match=unknown):
                call(update_model)

        def test_a_update_can_grow_a_dimension(self):
            """Appending rows is an update — the Benders master, in three lines."""
            master = named_spec('update_benders_master')
            invest = pl.DataFrame({'generator': ['wind', 'gas'], 'value': [90.0, 30.0]})

            def cuts(n: int) -> dict[str, pl.DataFrame]:
                return {
                    'cut_const': pl.DataFrame({'cut': list(range(n)), 'value': [500.0 * (i + 1) for i in range(n)]}),
                    'cut_slope': pl.DataFrame(
                        {
                            'cut': [i for i in range(n) for _ in range(2)],
                            'generator': ['wind', 'gas'] * n,
                            'value': [-5.0 * (i + 1) for i in range(n) for _ in range(2)],
                        }
                    ),
                }

            with (
                sps.solve(
                    master, {'invest': invest, **cuts(3)} | {'cut': [0, 1, 2], 'generator': ['wind', 'gas']}
                ) as reference,
                sps.build(master, {'invest': invest, **cuts(1)} | {'cut': [0], 'generator': ['wind', 'gas']}) as model,
            ):
                model.solve()
                grown = model.update(cuts(3) | {'cut': [0, 1, 2]}).solve()

                assert grown.objective == pytest.approx(reference.objective), (
                    'the grown master answers as a fresh build'
                )
                assert grown.primal('cap').equals(reference.primal('cap'))
                assert model.metrics().solver_instances == 1, 'rows added after the last are added to the loaded solver'

        @pytest.mark.parametrize(
            'grow',
            [
                pytest.param({'cut': [0, 1, 2]}, id='rows-after-the-last-are-added'),
                pytest.param({'cut': [0, 1, 2], 'invest': [80.0, 35.0]}, id='with-new-costs-on-the-loaded-columns'),
                pytest.param({'cut': [2, 0, 1]}, id='a-new-first-row-of-the-same-pattern-moves-numbers-only'),
                pytest.param({'cut': [0, 2]}, id='a-row-swapped-for-one-of-the-same-pattern-is-a-push'),
                pytest.param({'cut': [1]}, id='a-row-gone-is-deleted'),
                pytest.param({'cut': [2, 3, 4]}, id='two-rows-gone-beside-new-ones-of-their-pattern'),
            ],
        )
        def test_a_grown_master_answers_as_a_fresh_build(self, grow):
            """An update that adds or drops cuts answers as a fresh build, on the solver it loaded first."""
            master = named_spec('update_benders_master')
            labels = grow['cut']
            invest = pl.DataFrame({'generator': ['wind', 'gas'], 'value': grow.get('invest', [90.0, 30.0])})
            slopes = {0: (-5.0, -1.0), 1: (-2.0, -7.0), 2: (-4.0, -3.0), 3: (-30.0, -30.0), 4: (-40.0, -40.0)}

            def cuts(at: list[int]) -> dict[str, pl.DataFrame]:
                return {
                    'cut': pl.DataFrame({'cut': at}),
                    'cut_const': pl.DataFrame({'cut': at, 'value': [400.0 + 150.0 * i for i in at]}),
                    'cut_slope': pl.DataFrame(
                        {
                            'cut': [i for i in at for _ in range(2)],
                            'generator': ['wind', 'gas'] * len(at),
                            'value': [v for i in at for v in slopes[i]],
                        }
                    ),
                }

            first = {
                'invest': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [90.0, 30.0]}),
                'generator': ['wind', 'gas'],
            }
            with (
                sps.solve(master, first | {'invest': invest} | cuts(labels)) as reference,
                sps.build(master, first | cuts([0, 1])) as model,
            ):
                model.solve()
                grown = model.update({'invest': invest} | cuts(labels)).solve()

                assert grown.objective == pytest.approx(reference.objective, rel=1e-9), (
                    'the grown model costs what a fresh build costs'
                )
                assert grown.primal('cap').sort('generator').equals(reference.primal('cap').sort('generator'))
                assert grown.dual('optimality_cut').sort('cut')['value'].to_list() == pytest.approx(
                    reference.dual('optimality_cut').sort('cut')['value'].to_list(), abs=1e-9
                ), 'each cut is priced as in a fresh build'
                assert model.metrics().solver_instances == 1, 'rows gone and rows added are taken in place'

        @pytest.mark.parametrize(
            ('was', 'now'),
            [
                pytest.param([1.0, 1.0, 0.0], [1.0, 1.0, 1.0], id='rows-a-condition-kept-now-built-everywhere'),
                pytest.param([1.0, 1.0, 1.0], [0.0, 1.0, 1.0], id='rows-built-everywhere-now-kept-by-a-condition'),
            ],
        )
        def test_a_floor_its_condition_now_settles_answers_as_a_fresh_build(self, was: list[float], now: list[float]):
            """`z_floor` is built where `on` is positive, and the data settles that condition at every generator or none."""
            generators = ['wind', 'gas', 'sun']
            master = named_spec(
                'update_benders_master',
                {
                    'parameters': {'on': {'dims': ['generator']}},
                    'constraints': {
                        'z_floor': {'dims': ['generator'], 'where': 'on > 0', 'expression': 'cap + theta >= 700'}
                    },
                },
            )
            first = {
                'invest': pl.DataFrame({'generator': generators, 'value': [90.0, 30.0, 60.0]}),
                'generator': generators,
                'cut': [0],
                'cut_const': pl.DataFrame({'cut': [0], 'value': [400.0]}),
                'cut_slope': pl.DataFrame({'cut': [0, 0, 0], 'generator': generators, 'value': [-5.0, -1.0, -3.0]}),
            }

            def on(values: list[float]) -> dict[str, pl.DataFrame]:
                return {'on': pl.DataFrame({'generator': generators, 'value': values})}

            with sps.build(master, first | on(was)) as model, sps.solve(master, first | on(now)) as reference:
                model.solve()
                updated = model.update(on(now)).solve()
                assert updated.objective == pytest.approx(reference.objective, rel=1e-9), (
                    'the updated model costs what a fresh build costs'
                )
                assert updated.primal('cap').sort('generator').equals(reference.primal('cap').sort('generator'))

        @pytest.mark.parametrize(
            'steps',
            [
                pytest.param([3, 5], id='cuts-grown-twice'),
                pytest.param([3, 1], id='cuts-gone-after-cuts-added'),
            ],
        )
        def test_cuts_followed_by_another_constraint_answer_as_a_fresh_build(self, steps: list[int]):
            """New cut rows land before `z_floor`'s, and HiGHS adds them after its own last; each answer is a fresh build's."""
            master, first, cuts = FLOORED_MASTER, FLOORED_MASTER_FIRST, _floored_master_cuts
            with sps.build(master, first | cuts(2)) as model:
                previous = model.solve(outputs={'basis'})
                for n in steps:
                    grown = model.update(cuts(n)).solve(start=previous, outputs={'basis'})
                    with sps.solve(master, first | cuts(n)) as reference:
                        assert grown.objective == pytest.approx(reference.objective, rel=1e-9), (
                            'the grown model costs what a fresh build costs'
                        )
                        for name, by in (('optimality_cut', 'cut'), ('z_floor', 'generator')):
                            assert grown.dual(name).sort(by)['value'].to_list() == pytest.approx(
                                reference.dual(name).sort(by)['value'].to_list(), abs=1e-9
                            ), 'each row is priced as in a fresh build, whichever row HiGHS holds it at'
                    previous = grown
                assert model.metrics().solver_instances == 1, 'rows gone and rows added are taken in place'

        def test_a_mixed_integer_model_that_gains_a_row_before_its_last_answers_as_a_fresh_build(self):
            """A MIP that keeps HiGHS through a new cut row reads back with no prices to reorder (#2448)."""
            master = named_spec(
                'update_benders_master',
                {
                    'variables': {
                        'cap': {'dims': ['generator'], 'domain': 'integer', 'bounds': {'lower': 0, 'upper': 100}}
                    },
                    'constraints': {'z_floor': {'dims': ['generator'], 'expression': 'cap + theta >= 1'}},
                },
            )

            def cuts(n: int) -> dict[str, object]:
                return {
                    'cut': list(range(n)),
                    'cut_const': pl.DataFrame({'cut': list(range(n)), 'value': [400.0 + 150.0 * i for i in range(n)]}),
                    'cut_slope': pl.DataFrame(
                        {
                            'cut': [i for i in range(n) for _ in range(2)],
                            'generator': ['wind', 'gas'] * n,
                            'value': [-5.0 + i for i in range(n) for _ in range(2)],
                        }
                    ),
                }

            first = {
                'invest': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [90.0, 30.0]}),
                'generator': ['wind', 'gas'],
            }
            with sps.build(master, first | cuts(2)) as model, sps.solve(master, first | cuts(3)) as reference:
                model.solve()
                grown = model.update(cuts(3)).solve()
                assert grown.objective == pytest.approx(reference.objective, rel=1e-9), (
                    'the grown model costs what a fresh build costs'
                )
                assert grown.primal('cap').sort('generator').equals(reference.primal('cap').sort('generator'))
                assert model.metrics().solver_instances == 1, 'a new row before the last keeps the loaded solver'

        @pytest.mark.parametrize(
            ('spec', 'first', 'then'),
            [
                pytest.param(
                    'absence_scalar_slack',
                    {'f': ['a', 'b'], 'cost': pl.DataFrame({'f': ['a', 'b'], 'value': [1.0, 2.0]}), 'budget': 500.0},
                    {'budget': 1500.0},
                    id='a-variable-its-condition-now-builds',
                ),
                pytest.param(
                    'update_mapped_onto_a_bus',
                    {
                        'unit': ['u1', 'u2'],
                        'unit.bus': pl.DataFrame({'unit': ['u1', 'u2'], 'bus': ['n', 's']}),
                        'cost': pl.DataFrame({'unit': ['u1', 'u2'], 'value': [1.0, 2.0]}),
                        'bus': ['n', 's'],
                        'load': pl.DataFrame({'bus': ['n', 's'], 'value': [3.0, 4.0]}),
                    },
                    {'bus': ['a', 'n', 's'], 'load': pl.DataFrame({'bus': ['a', 'n', 's'], 'value': [0.0, 3.0, 4.0]})},
                    id='a-mapping-onto-a-dimension-that-gained-a-label',
                ),
                pytest.param(
                    'update_cased_charge',
                    {
                        'g': ['a', 'b'],
                        'price': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 2.0]}),
                        'on': pl.DataFrame({'g': ['a', 'b'], 'value': [1.0, 0.0]}),
                    },
                    {'on': pl.DataFrame({'g': ['a', 'b'], 'value': [0.0, 1.0]})},
                    id='an-objective-its-cases-condition-moved',
                ),
            ],
        )
        def test_what_an_update_moves_beside_a_kept_part_answers_as_a_fresh_build(
            self, spec: str, first: dict, then: dict
        ):
            """A rebuild keeps columns, an objective and a dimension's table only where nothing they read moved."""
            with sps.build(named_spec(spec), first) as model, sps.solve(named_spec(spec), first | then) as reference:
                model.solve()
                updated = model.update(then).solve()
                assert updated.termination_condition == reference.termination_condition == 'optimal'
                assert updated.objective == pytest.approx(reference.objective, rel=1e-9), (
                    'the updated model costs what a fresh build costs'
                )
                assert model.metrics().columns == reference.metrics.columns, 'and holds the columns a fresh build holds'

        @pytest.mark.parametrize(
            ('kinds', 'kept'),
            [
                pytest.param(['cheap', 'dear'], 3, id='cuts-alone-keep-the-columns-the-other-rows-and-the-objective'),
                pytest.param(['dear', 'cheap'], 0, id='a-new-mapping-builds-what-spans-its-dimension-again'),
            ],
        )
        def test_a_master_given_cuts_answers_as_a_fresh_build(self, kinds: list[str], kept: int):
            """The objective prices each generator through the mapping to its kind, so a new mapping is a new objective and new `z_floor` rows."""
            master = named_spec(
                'update_benders_master',
                {
                    'constraints': {'z_floor': {'dims': ['generator'], 'expression': 'cap + theta >= 1'}},
                    'dimensions': {'kind': {'dtype': 'str'}},
                    'mappings': {'generator': {'kind': {'dim': 'kind'}}},
                    'parameters': {'price': {'dims': ['kind']}},
                    'objective': {'expression': 'sum(cap * at(price, by=generator[kind])) + theta'},
                },
            )

            def cuts(n: int) -> dict[str, object]:
                return {
                    'cut': list(range(n)),
                    'cut_const': pl.DataFrame({'cut': list(range(n)), 'value': [400.0 + 150.0 * i for i in range(n)]}),
                    'cut_slope': pl.DataFrame(
                        {
                            'cut': [i for i in range(n) for _ in range(2)],
                            'generator': ['wind', 'gas'] * n,
                            'value': [-100.0 + i for i in range(n) for _ in range(2)],
                        }
                    ),
                }

            def mapped(of: list[str]) -> dict[str, object]:
                return {'generator.kind': pl.DataFrame({'generator': ['wind', 'gas'], 'kind': of})}

            first = {
                'price': pl.DataFrame({'kind': ['cheap', 'dear'], 'value': [30.0, 90.0]}),
                'invest': pl.DataFrame({'generator': ['wind', 'gas'], 'value': [0.0, 0.0]}),
                'kind': ['cheap', 'dear'],
                'generator': ['wind', 'gas'],
            } | mapped(['cheap', 'dear'])
            changed = cuts(3) | (mapped(kinds) if kinds != ['cheap', 'dear'] else {})
            with (
                sps.solve(master, first | cuts(3) | mapped(kinds)) as reference,
                sps.build(master, first | cuts(2)) as model,
            ):
                model.solve()
                grown = model.update(changed).solve()
                laps = model.timings().filter(pl.col('run') == 1)

                assert grown.objective == pytest.approx(reference.objective, rel=1e-9), (
                    'the grown model costs what a fresh build costs'
                )
                assert grown.primal('cap').sort('generator')['value'].to_list() == pytest.approx(
                    reference.primal('cap').sort('generator')['value'].to_list(), abs=1e-9
                ), 'each generator is bought as in a fresh build'
                assert grown.dual('z_floor').sort('generator')['value'].to_list() == pytest.approx(
                    reference.dual('z_floor').sort('generator')['value'].to_list(), abs=1e-9
                ), 'a kept row, moved after the new cuts, is priced as in a fresh build'
                assert laps.filter(pl.col('step') == 'kept').height == kept, 'only what read no new source is kept'

        def test_new_numbers_on_a_row_the_build_dropped_are_refused_as_a_fresh_build_refuses_them(self):
            """`a` has no row at t=2, so `limit` drops that row, and a zero divisor there is still refused as a fresh build refuses it."""
            spec = named_spec(
                'over_t',
                {
                    'parameters': {'a': {'dims': ['t'], 'missing': 0}, 'cap': {'dims': ['t']}, 'eff': {'dims': ['t']}},
                    'constraints': {'limit': {'dims': ['t'], 'expression': 'a * x <= cap / eff'}},
                },
            )
            t = [0, 1, 2]
            data = {
                't': t,
                'a': pl.DataFrame({'t': [0, 1], 'value': [1.0, 1.0]}),
                'cap': pl.DataFrame({'t': t, 'value': [5.0, 5.0, 5.0]}),
                'eff': pl.DataFrame({'t': t, 'value': [1.0, 1.0, 1.0]}),
            }
            change = {'eff': pl.DataFrame({'t': t, 'value': [1.0, 1.0, 0.0]})}
            with pytest.raises(sps.errors.DataError, match='eff') as fresh:
                sps.build(spec, data | change)
            with sps.build(spec, data) as model, pytest.raises(sps.errors.DataError) as updated:
                model.update(change)
            assert str(updated.value) == str(fresh.value), 'the update refuses what a fresh build refuses, in its words'

        def test_diagnostics_report_the_shape_the_solver_was_handed(self):
            """The size question `check` cannot answer, needing no data where this needs all of it."""
            with sps.build(DISPATCH_YAML, update_sources() | UPDATE_COORDINATES) as model:
                model.solve()
                seen = model.metrics()

                assert (seen.columns, seen.rows) == (
                    len(UPDATE_SNAPSHOTS) * len(UPDATE_GENERATORS),
                    len(UPDATE_SNAPSHOTS),
                ), 'a column per snapshot and generator, a balance row per snapshot'
                assert seen.nonzeros == seen.columns, (
                    'one balance row per snapshot, one coefficient per generator in it'
                )
                assert model.diagnostics().omissions.is_empty(), 'every declared row reached the solver'

            assert model.metrics().nonzeros == seen.nonzeros, 'a released model still says how big it was'

    class TestAChangeOfNumbersAlone:
        """New numbers at the coordinates they had are read onto the standing build, and anything else builds in full."""

        @pytest.mark.parametrize(
            ('entries', 'change', 'skips', 'loads'),
            [
                pytest.param({}, {'cap': [8.0, 9.0]}, True, 1, id='a bound'),
                pytest.param({}, {'demand': [5.0]}, True, 1, id='a constant'),
                pytest.param({}, {'price': [3.0, 1.0]}, True, 1, id='a cost'),
                pytest.param({}, {'price': [0.0, 2.0]}, True, 1, id='a cost falling to zero shrinks the objective'),
                pytest.param(
                    {'constraints': {'meet': {'expression': COEFFICIENT}}},
                    {'eff': [0.5, 2.0]},
                    True,
                    1,
                    id='a coefficient',
                ),
                pytest.param(
                    {
                        'constraints': {
                            'meet': {'expression': COEFFICIENT},
                            'each': {'dims': ['generator'], 'expression': 'p <= cap'},
                        }
                    },
                    {'eff': [0.0, 2.0]},
                    True,
                    2,
                    id='a coefficient to zero before another constraint',
                ),
                pytest.param(
                    {'constraints': {'meet': {'expression': 'sum(p / eff, over=generator) >= demand'}}},
                    {'eff': [0.5, 2.0]},
                    True,
                    1,
                    id='a divisor',
                ),
                pytest.param(
                    {'variables': {'p': {'where': 'on > 0'}}},
                    {'on': [0.0, 1.0]},
                    False,
                    1,
                    id='a variable where, whose column gone is deleted from the loaded solver',
                ),
                pytest.param(
                    {'constraints': {'meet': {'where': 'demand > 10'}}},
                    {'demand': [15.0]},
                    False,
                    1,
                    id='a constraint where, whose new row is added to the loaded solver',
                ),
                pytest.param(
                    {'parameters': {'cap': {'missing': 'absent'}}},
                    {'cap': pl.DataFrame({'generator': ['a'], 'value': [8.0]})},
                    False,
                    1,
                    id='fewer coordinates',
                ),
                pytest.param({}, {'generator': UPDATE_ROLE_GENERATORS}, False, 1, id='a dimension'),
            ],
        )
        def test_new_numbers_are_read_again_on_the_old_indices_only_where_nothing_else_can_change(
            self, spliced, entries, change, skips, loads
        ):
            """Numbers that feed bounds, constants, linear coefficients and costs at their coordinates skip the build."""
            spec = override(UPDATE_ROLES, [entries])
            new = {
                name: _roles(**{name: value})[name]
                if name in UPDATE_ROLES.parameters and isinstance(value, list)
                else value
                for name, value in change.items()
            }
            with sps.build(spec, UPDATE_ROLE_DATA) as model, sps.build(spec, UPDATE_ROLE_DATA | new) as reference:
                model.solve()
                model.update(new)
                _same_tables(model._built.tables, reference._built.tables)
                assert model.solve().objective == pytest.approx(reference.solve().objective), (
                    'a fresh build answers alike'
                )
                assert bool(spliced) is skips, f'the update {"skipped" if spliced else "ran"} the build'
                assert model.metrics().solver_instances == loads, f'loaded {model.metrics().solver_instances} times'

        def test_a_change_of_numbers_alone_hands_over_what_a_fresh_build_does(self, port):
            """Each real-valued parameter of a port, its numbers changed alone, gives a fresh build's tables and diagnostics, whichever way the update went."""
            if port['name'] in TOO_SLOW_TO_RESCALE:
                pytest.skip(f'{port["name"]} is too slow to rescale — see TOO_SLOW_TO_RESCALE')
            spec = to_spec(port['spec']).expand()
            given = _declared(port_sources(port['name']), spec.program)
            with sps.build(spec, given) as model:
                for name, value in given.items():
                    if not (isinstance(value, pl.DataFrame) and value.schema.get('value') == pl.Float64):
                        continue
                    change = {name: value.with_columns(pl.col('value') * 1.25 + 0.5)}
                    try:
                        reference = sps.build(spec, given | change)
                    except sps.errors.SpecsolveError:
                        continue
                    with reference:
                        model.update(change)
                        where = f'{port["name"]} {name}'
                        _same_tables(model._built.tables, reference._built.tables)
                        _same_diagnostics(model, reference, where)
                    model.update({name: value})

        @pytest.mark.parametrize(
            ('spec', 'data', 'change'),
            [
                pytest.param(
                    CASES_ON_A_VARIABLE,
                    {'t': [0, 1, 2, 3], 'flag': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [True, False, True, False]})},
                    {'flag': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [False, False, True, True]})},
                    id='a cases condition',
                ),
                pytest.param(
                    SHIFT_BY_A_PARAMETER,
                    {
                        'g': ['a', 'b'],
                        't': [0, 1, 2],
                        'lead': pl.DataFrame(
                            {'g': ['a', 'b'], 'value': [1, 1]}, schema={'g': pl.String, 'value': pl.Int64}
                        ),
                    },
                    {
                        'lead': pl.DataFrame(
                            {'g': ['a', 'b'], 'value': [0, 1]}, schema={'g': pl.String, 'value': pl.Int64}
                        )
                    },
                    id='a shift offset',
                ),
            ],
        )
        def test_a_parameter_that_picks_which_coefficients_exist_is_built_again(self, spliced, spec, data, change):
            """A `cases:` condition over variables, or a shift's named offset, decides which coefficients exist without scaling a variable."""
            with sps.build(spec, data) as model, sps.build(spec, data | change) as reference:
                model.update(change)
                _same_tables(model._built.tables, reference._built.tables)
            assert not spliced, 'a parameter that decides which coefficients exist was read again on the old indices'

    class TestWhenTheSolverIsLoadedAgain:
        @pytest.mark.parametrize('rung', ENTRY_RUNGS)
        def test_only_a_update_that_moves_a_solver_index_loads_the_solver_again(self, rung, solver_name):
            """The fast path is taken exactly when the structure stayed the same."""
            spec, given = _rung_case(rung, DISPATCH_YAML)
            with sps.build(spec, given) as model:
                model.solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 1, 'the first solve has nothing loaded to keep'

                model.update(rung.change).solve(solver_name=solver_name)
                seen = model.metrics()
                expected = 1 if rung.keeps_the_solver or (rung.reshaped and solver_name in RESHAPING) else 2
                assert seen.solves == 2, 'both solves are counted whichever path each took'
                assert seen.solver_instances == expected, (
                    'an update that keeps every solver index pushes values onto the loaded solver, one that '
                    'drops or adds rows or columns reshapes it where the solver can, and any other loads it again'
                )

        def test_a_changed_coefficient_is_taken_in_place_and_taken_back(self, solver_name):
            """`eff` of `a` doubles and comes back, and each answer is a fresh build's with the solver loaded once."""
            doubled = {'eff': UPDATE_ROLE_DATA['eff'].with_columns(pl.Series('value', [2.0, 1.0]))}
            with sps.build(UPDATE_PER_ROW, UPDATE_ROLE_DATA) as model:
                model.solve(solver_name=solver_name)
                for data in (UPDATE_ROLE_DATA | doubled, UPDATE_ROLE_DATA):
                    with sps.build(UPDATE_PER_ROW, data) as reference:
                        got = model.update({'eff': data['eff']}).solve(solver_name=solver_name).objective
                        assert got == pytest.approx(reference.solve(solver_name=solver_name).objective), (
                            'a fresh build answers alike'
                        )
                assert model.metrics().solver_instances == 1, (
                    'the coefficients changed in place, so the solver stayed loaded'
                )

    class TestWhatAnUpdateReshapesInPlace:
        """Rows or columns gone, rows or columns added: HiGHS and Gurobi take them on the solver they loaded, and keep its basis."""

        @pytest.mark.parametrize(
            ('steps', 'discrete'),
            [
                pytest.param([_reshaped(gates=('g0', 'g1'))], False, id='rows-lost'),
                pytest.param([_reshaped(gates=('g1', 'g2'))], False, id='a-binding-row-lost'),
                pytest.param([_reshaped(gates=('g0', 'g3', 'g4'))], False, id='rows-lost-beside-rows-gained'),
                pytest.param([_reshaped(off=frozenset(list(SHORT_OF_G0)[::2]))], False, id='columns-gained'),
                pytest.param([_reshaped(off=SHORT_OF_G0_AND_G1)], False, id='columns-lost'),
                pytest.param(
                    [_reshaped(off=SHORT_OF_G0_AND_G1), _reshaped(off=SHORT_OF_G0_AND_G1, gates=('g0', 'g1', 'g5'))],
                    False,
                    id='two-updates-before-a-solve',
                ),
                pytest.param([_reshaped(opened=('g4',))], True, id='a-model-made-discrete'),
            ],
        )
        def test_an_update_that_drops_or_adds_rows_or_columns_keeps_the_solver(
            self, solver_name, monkeypatch, steps, discrete
        ):
            """Each answer is a fresh build's, on one solver, from fewer iterations than a cold solve where the model stays an LP."""
            loads = 1 if solver_name in RESHAPING else 2
            started: list[object] = []
            real_start = Solver.start
            monkeypatch.setattr(
                Solver, 'start', lambda self, given: (started.append(given), real_start(self, given))[1]
            )
            with sps.build(RESHAPED, RESHAPED_NUMBERS | steps[-1]) as fresh:
                reference = fresh.solve(solver_name=solver_name)
                cold = SIMPLEX_ITERATIONS[solver_name](fresh._solver)
                with sps.build(RESHAPED, RESHAPED_NUMBERS | _reshaped()) as model:
                    first = model.solve(solver_name=solver_name)
                    for step in steps:
                        model.update(step)
                    started.clear()
                    updated = model.solve(solver_name=solver_name)
                    warm = SIMPLEX_ITERATIONS[solver_name](model._solver)
                    assert model.metrics().solver_instances == loads, 'HiGHS and Gurobi reshape, and Xpress loads again'
                    assert updated.objective == pytest.approx(reference.objective, rel=1e-9), (
                        'the reshaped model costs what a fresh build costs'
                    )
                    for name in ('p', 'on'):
                        _alike_by_coordinate(
                            updated.primal(name), reference.primal(name), values=True, where=f'primal {name}'
                        )
                    assert model._solver._is_discrete is fresh._solver._is_discrete is discrete, (
                        'the integer column makes the reshaped model discrete, as it makes a fresh build'
                    )
                    if discrete:
                        assert not any(isinstance(given, Basis) for given in started), 'a basis starts no MIP'
                        return
                    for name in ('balance', 'capped'):
                        _alike_by_coordinate(
                            updated.dual(name), reference.dual(name), values=True, where=f'dual {name}'
                        )
            assert min(first.dual('capped')['value'].abs().to_list()[:2]) > 0, "g0's and g1's caps bind"
            assert warm < cold, 'the reshaped solver starts from the basis it ended on'

        def test_rows_gained_among_kept_rows_and_columns_are_matched_row_by_row(self, solver_name, monkeypatch):
            """A cap row gained, every loaded row and column kept: the loaded rows are compared at their lengths, with no key sorted, and no column's coefficients are gathered."""
            if solver_name not in RESHAPING:
                pytest.skip(f'{solver_name} never reshapes')
            answered: list[object] = []
            real = Solver._appended
            monkeypatch.setattr(
                Solver, '_appended', lambda self, *args: (answered.append(out := real(self, *args)), out)[1]
            )
            gathered: list[object] = []
            module = sys.modules[Solver.__module__]
            real_entries = module._column_entries
            monkeypatch.setattr(
                module, '_column_entries', lambda *args: (gathered.append(args), real_entries(*args))[1]
            )
            first, then = _reshaped(gates=('g0', 'g1', 'g2')), _reshaped(gates=('g0', 'g1', 'g2', 'g3'))
            with sps.build(RESHAPED, RESHAPED_NUMBERS | first) as model:
                model.solve(solver_name=solver_name)
                model.update(then).solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 1, 'the gained row is added in place'
            assert len(answered) == 1 and answered[0] is not None, 'the row-by-row match said yes, once'
            assert not gathered, 'no column was added, so no column entries were gathered'

        def test_a_mixed_integer_model_reshaped_with_a_row_before_its_last_answers_as_a_fresh_build(self, solver_name):
            """A MIP whose new cap row stands before its integer row reads back with no prices to reorder (#2448)."""
            first, then = _reshaped(opened=('g4',)), _reshaped(gates=('g0', 'g1', 'g2', 'g3'), opened=('g4',))
            with (
                sps.build(RESHAPED, RESHAPED_NUMBERS | first) as model,
                sps.solve(RESHAPED, RESHAPED_NUMBERS | then, solver_name=solver_name) as reference,
            ):
                model.solve(solver_name=solver_name)
                updated = model.update(then).solve(solver_name=solver_name)
                assert model.metrics().solver_instances == (1 if solver_name in RESHAPING else 2), (
                    'HiGHS and Gurobi reshape, and Xpress loads again'
                )
                assert updated.objective == pytest.approx(reference.objective, rel=1e-9), (
                    'the reshaped MIP costs what a fresh build costs'
                )
                for name in ('p', 'on'):
                    _alike_by_coordinate(
                        updated.primal(name), reference.primal(name), values=True, where=f'primal {name}'
                    )

        def test_numbers_moved_with_a_reshape_and_after_it_land_where_the_solver_holds_them(self, solver_name):
            """New costs, bounds, constants and coefficients, in the update that reshapes and in one after it, answer as a fresh build.

            The new `g0` cap row and the columns gained stand before rows and
            columns the solver loaded, so neither map is the identity.
            """
            first = _reshaped(gates=('g1', 'g2'))
            reshaped = _reshaped(off=frozenset(list(SHORT_OF_G0)[::2]))
            steps = [reshaped | _spread(RESHAPED_NUMBERS, 1.0), _spread(RESHAPED_NUMBERS, 2.0)]
            with sps.build(RESHAPED, RESHAPED_NUMBERS | first) as model:
                model.solve(solver_name=solver_name)
                given = RESHAPED_NUMBERS | first
                for step in steps:
                    given = given | step
                    updated = model.update(step).solve(solver_name=solver_name)
                    with sps.solve(RESHAPED, given, solver_name=solver_name) as reference:
                        assert updated.objective == pytest.approx(reference.objective, rel=1e-9), (
                            'the moved numbers cost what a fresh build costs'
                        )
                        for name, read in (('p', 'primal'), ('balance', 'dual'), ('capped', 'dual')):
                            _alike_by_coordinate(
                                getattr(updated, read)(name), getattr(reference, read)(name), values=True, where=name
                            )
                assert model.metrics().solver_instances == (1 if solver_name in RESHAPING else 2), (
                    'HiGHS and Gurobi reshape, and Xpress loads again there; each pushes the numbers after'
                )

        @pytest.mark.parametrize(
            ('patch', 'opened', 'solvers'),
            [
                pytest.param(
                    {'objective': {'expression': 'sum(p * p * cost) - sum(on)'}},
                    (),
                    ('highs',),
                    id='a-quadratic-objective',
                ),
                pytest.param(
                    {
                        'sos': {'pick': {'variable': 'on', 'along': 'generator', 'type': 1}},
                    },
                    ('g4', 'g5'),
                    ('gurobi',),
                    id='a-set',
                ),
            ],
        )
        def test_a_model_beyond_rows_and_columns_is_loaded_again(self, solver_name, patch, opened, solvers):
            """A quadratic objective is handed over in the tables' own indices, and a set over columns, so either reloads.

            Gurobi's size-limited licence refuses a quadratic model this large, and HiGHS takes no set.
            """
            if solver_name not in solvers:
                pytest.skip(f'the case is on {", ".join(solvers)}')
            spec = override(RESHAPED, [patch])
            after = _reshaped(gates=('g0', 'g1'), opened=opened)
            with (
                sps.build(spec, RESHAPED_NUMBERS | _reshaped(opened=opened)) as model,
                sps.solve(spec, RESHAPED_NUMBERS | after, solver_name=solver_name) as reference,
            ):
                model.solve(solver_name=solver_name)
                updated = model.update(after).solve(solver_name=solver_name)
                assert model.metrics().solver_instances == 2, 'a row gone from this model loads the solver again'
                assert updated.termination_condition == reference.termination_condition == 'optimal'
                assert updated.objective == pytest.approx(reference.objective, rel=1e-6), 'and answers as a fresh build'

    class TestWhatAnUpdateReadsAgain:
        @pytest.mark.parametrize(
            ('change', 'checked'),
            [
                pytest.param(
                    {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [41.0, 81.0, 56.0, 96.0]})},
                    {'load'},
                    id='a parameter alone',
                ),
                pytest.param({'snapshot': UPDATE_SNAPSHOTS}, {'load'}, id='a dimension and the parameter over it'),
                pytest.param(
                    {'generator': UPDATE_GENERATORS}, {'p_max', 'cost'}, id='a dimension and the parameters over it'
                ),
            ],
        )
        @pytest.mark.parametrize(
            ('held', 'check'),
            [
                pytest.param(_sources, 'checked_parameter', id='shape'),
                pytest.param(_encoding, '_refuse_unknown_or_repeated_coordinates', id='content'),
            ],
        )
        def test_an_update_checks_again_only_the_parameters_it_can_change(
            self, update_model, monkeypatch, change, checked, held, check
        ):
            """A parameter whose own source and whose dimensions' labels an update leaves alone is neither shaped nor checked again."""
            real = getattr(held, check)
            seen: list[str] = []

            def spy(name, *args, **kwargs):
                seen.append(name)
                return real(name, *args, **kwargs)

            monkeypatch.setattr(held, check, spy)
            update_model.update(change)
            assert set(seen) == checked, f'the update checked {sorted(seen)} again'

    class TestAPortUpdatedAnswersWhatAFreshBuildAnswers:
        def test_each_number_of_a_port_updated_in_turn_writes_what_a_fresh_build_writes(
            self, port: dict[str, Any], tmp_path: Path
        ) -> None:
            """Each numeric parameter moved in turn on one model, then all put back in one update: a fresh build's LP file."""
            spec = to_spec(port['spec']).expand()
            given = port_sources(port['name'])
            moves = {name: moved for name, table in sorted(given.items()) if (moved := _moved(table)) is not None}
            assert moves, f'{port["name"]} has no number to move, so it checks nothing'
            current = dict(given)
            with sps.build(spec, given) as model, sps.build(spec, given) as first:
                for name, moved in moves.items():
                    current[name] = moved
                    with sps.build(spec, current) as fresh:
                        difference = _first_difference(model.update({name: moved}), fresh, tmp_path)
                    assert difference is None, f'after updating {name!r}, {difference}'
                model.update({name: given[name] for name in moves})
                assert _first_difference(model, first, tmp_path) is None, 'every number put back writes the first file'


class TestRefusals:
    class TestWhatAnUpdateTakesAndRefuses:
        def test_an_update_after_a_dimension_file_is_rewritten_short_of_a_label_is_refused(self, tmp_path):
            """A dimension file rewritten in place counts as changed, where `cost` and `p_max` kept the old labels."""
            path = tmp_path / 'generator.parquet'
            pl.DataFrame({'generator': UPDATE_GENERATORS}).write_parquet(path)
            with sps.build(
                DISPATCH_YAML, update_sources() | {'snapshot': UPDATE_SNAPSHOTS, 'generator': path}
            ) as model:
                pl.DataFrame({'generator': ['wind', 'gas']}).write_parquet(path)
                with pytest.raises(sps.errors.DataError, match="parameter 'cost' has value"):
                    model.update(_load(41.0, 81.0, 56.0, 96.0))

        def test_an_update_after_a_refused_one_reads_the_refused_source_again(self, update_model):
            """The refused `load` is still the model's source, so an update of `cost` alone is refused for it, as a fresh build is."""
            with pytest.raises(sps.errors.DataError):
                update_model.update({'load': pl.DataFrame({'snapshot': [0, 0, 1], 'value': [1.0, 2.0, 3.0]})})
            with pytest.raises(sps.errors.DataError, match='load'):
                update_model.update({'cost': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [9.0, 2.0, 1.0]})})


class TestEdgeCases:
    class TestAnUpdateAnswersWhatAFreshBuildAnswers:
        def test_a_solve_asking_for_other_options_loads_the_model_again(self, update_model):
            """Options are recorded at the load, so they are part of what may be kept."""
            update_model.solve(solver_options={'time_limit': 60.0})
            update_model.solve(solver_options={'time_limit': 120.0})
            assert update_model.metrics().solver_instances == 2, 'a solver told the first options cannot be told others'
            update_model.solve(solver_options={'time_limit': 120.0})
            assert update_model.metrics().solver_instances == 2, 'the same options ask for the model the solver holds'

        def test_a_coefficient_reaches_highs_as_given_down_to_its_cut_and_one_below_it_warns(self):
            """HiGHS holds a coefficient below its own default cut; only a last-bit difference stays as loaded."""
            spec = named_spec(
                'scalar',
                {
                    'parameters': {'a': {'dims': []}},
                    'variables': {'x': {'bounds': {'lower': 0}}},
                    'constraints': {'c': {'dims': [], 'expression': 'a * x >= 0.001'}},
                },
            )
            with sps.build(spec, {'a': pl.DataFrame({'value': [5e-10]})}) as model:
                model.solve().close()
                assert list(model._solver.handle.getLp().a_matrix_.value_) == [5e-10], 'held below the default of 1e-9'
                model.update({'a': pl.DataFrame({'value': [1.0]})}).solve().close()
                model.update({'a': pl.DataFrame({'value': [1.0 + 1e-9]})}).solve().close()
                assert list(model._solver.handle.getLp().a_matrix_.value_) == [1.0 + 1e-9], (
                    'a 1e-9 change reached HiGHS'
                )
                with pytest.warns(sps.errors.SpecsolveWarning, match=r'drops 1 constraint coefficient.*5e-13.*1e-12'):
                    model.update({'a': pl.DataFrame({'value': [5e-13]})}).solve().close()
                assert model.metrics().solver_instances == 1, 'each coefficient went in place, not by a load'

    class TestWhatAnUpdateTakesAndRefuses:
        def test_an_update_keeps_a_one_shot_source_it_does_not_replace(self):
            """An update read every source again, so a one-shot source the build had spent came back empty."""
            cap = pl.DataFrame({'generator': ['a', 'b'], 'value': [10.0, 10.0]})
            with sps.build(UPDATE_ROLES, UPDATE_ROLE_DATA | {'generator': iter(['a', 'b']), 'cap': cap}) as model:
                assert model.solve().objective == pytest.approx(8.0), (
                    'the demand, met from the generators the build read'
                )
                updated = model.update({'demand': pl.DataFrame({'value': [9.0]})}).solve()
                assert updated.objective == pytest.approx(9.0), 'the new demand, met from the generators the build read'

        @pytest.mark.parametrize(
            'one_shot',
            [
                pytest.param(_labels_as_an_iterator, id='labels-iterator'),
                pytest.param(_cap_as_a_record_batch_reader, id='parameter-record-batch-reader'),
            ],
        )
        def test_an_update_keeps_a_one_shot_iterator_or_record_batch_reader_it_does_not_replace(self, one_shot):
            """An update read every source again, so a one-shot source the build had spent came back empty."""
            with sps.build(UPDATE_ROLES, one_shot()) as model:
                assert model.solve().objective == pytest.approx(8.0), (
                    'the demand, met from the generators the build read'
                )
                updated = model.update({'demand': pl.DataFrame({'value': [9.0]})}).solve()
                assert updated.objective == pytest.approx(9.0), 'the new demand, met from the generators the build read'

        def test_an_update_interrupted_while_choosing_what_to_keep_reads_every_source_again(
            self, update_model, monkeypatch
        ):
            """An update stopped after its `load` joined the sources leaves no build to keep from, so the next reads it."""
            load = _load(10.0, 20.0, 30.0, 40.0)
            cost = {'cost': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [1.0, 2.0, 60.0]})}
            choose = _api._unchanged

            def interrupted(*args):
                monkeypatch.setattr(_api, '_unchanged', choose)
                raise KeyboardInterrupt

            monkeypatch.setattr(_api, '_unchanged', interrupted)
            with pytest.raises(KeyboardInterrupt):
                update_model.update(load)
            update_model.update(cost)
            with sps.build(DISPATCH_YAML, update_sources() | UPDATE_COORDINATES | load | cost) as fresh:
                expected = fresh.solve().objective
            assert update_model.solve().objective == pytest.approx(expected), 'the load given last, not the one built'

        @pytest.mark.parametrize(
            ('labels', 'refusal'),
            [
                pytest.param(['gas', 'wind', 'solar'], None, id='reordered'),
                pytest.param(['wind', 'gas'], "parameter 'cost' has value", id='short-of-a-label'),
            ],
        )
        def test_an_update_after_a_dimension_file_is_rewritten_answers_what_a_fresh_build_does(
            self, tmp_path, labels, refusal
        ):
            """A dimension file rewritten in place counts as changed, where `cost` and `p_max` kept the old labels' type."""
            path = tmp_path / 'generator.parquet'
            pl.DataFrame({'generator': UPDATE_GENERATORS}).write_parquet(path)
            data = update_sources() | {'snapshot': UPDATE_SNAPSHOTS, 'generator': path}
            load = pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [41.0, 81.0, 56.0, 96.0]})
            with sps.build(DISPATCH_YAML, data) as model:
                pl.DataFrame({'generator': labels}).write_parquet(path)
                if refusal is not None:
                    with pytest.raises(sps.errors.DataError, match=refusal):
                        model.update({'load': load})
                    return
                with sps.build(DISPATCH_YAML, data | {'load': load}) as fresh:
                    expected = fresh.solve().objective
                assert model.update({'load': load}).solve().objective == pytest.approx(expected), (
                    'as a fresh build answers'
                )

        def test_an_update_keeps_a_filled_parameter_with_the_coordinates_its_data_gave(self):
            """`derate` is `missing: 1` with a row for `gas` alone, so `where: derate` caps only `gas`, after the update too."""
            spec = override(to_spec(DISPATCH_YAML), [DERATED])
            derate = pl.DataFrame({'generator': ['gas'], 'value': [0.5]})
            data = update_sources() | UPDATE_COORDINATES | {'derate': derate}
            load = pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [41.0, 81.0, 56.0, 96.0]})
            with sps.build(spec, data) as model:
                rows = model.metrics().rows
                model.update({'load': load})
                assert model.metrics().rows == rows, 'the same rows, derated for gas alone'
                with sps.build(spec, data | {'load': load}) as fresh:
                    assert model.solve().objective == pytest.approx(fresh.solve().objective), 'as a fresh build answers'

        def test_a_written_file_follows_the_update(self, update_model, tmp_path):
            """`write` reads the built model, so it reads the updated one."""
            update_model.write(tmp_path / 'before.lp')
            update_model.update({'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [7.0, 7.0, 7.0, 7.0]})})
            update_model.write(tmp_path / 'after.lp')

            after = (tmp_path / 'after.lp').read_text()
            assert (tmp_path / 'before.lp').read_text() != after
            assert '7' in after

    class TestAChangeOfNumbersAlone:
        """New numbers at the coordinates they had are read onto the standing build, and anything else builds in full."""

        @pytest.mark.parametrize(
            ('spec', 'before', 'after', 'constant_range'),
            [
                pytest.param(
                    NO_VARIABLE_LEFT,
                    _by_g(floor=1.0, on=False),
                    {'floor': _by_g(floor=4.0)['floor']},
                    [{'constraint': 'unmet', 'smallest': 4.0, 'largest': 4.0}],
                    id='a-row-with-no-variable-reports-its-constant',
                ),
                pytest.param(
                    IDLE,
                    _by_g(floor=1.0, ceiling=5.0, cap=[2.0, 3.0]),
                    {'floor': _by_g(floor=0.5)['floor'], 'ceiling': _by_g(ceiling=9.0)['ceiling']},
                    [],
                    id='an-entry-without-an-index',
                ),
            ],
        )
        def test_a_splice_reports_what_a_build_does(self, spliced, spec, before, after, constant_range):
            """A row with no variable is in `constant_range`, and an entry that holds nothing has no share to splice."""
            with sps.build(spec, before) as model, sps.build(spec, before | after) as reference:
                model.update(after)
                assert spliced, 'the numbers changed alone, so the update spliced them'
                _same_tables(model._built.tables, reference._built.tables)
                got, want = model.diagnostics(), reference.diagnostics()
                for table in ('omissions', 'sparse_parameters', 'coefficient_range', 'bound_range', 'constant_range'):
                    assert_frame_equal(getattr(got, table), getattr(want, table), rel_tol=1e-12, abs_tol=0.0)
                assert want.constant_range.to_dicts() == constant_range, 'every row the solver gets'

        @pytest.mark.parametrize(
            ('spec', 'data', 'change'),
            [
                pytest.param(
                    SHIFT_BY_A_PARAMETER,
                    {'g': ['a', 'b'], 't': [0, 1, 2], 'lead': pl.DataFrame({'g': ['a', 'b'], 'value': [1, 1]})},
                    {'lead': pl.DataFrame({'g': ['a', 'b'], 'value': [0, 1]})},
                    id='a shift offset',
                ),
                pytest.param(
                    override(UPDATE_ROLES, [{'parameters': {'cap': {'missing': 'absent'}}}]),
                    UPDATE_ROLE_DATA | {'cap': pl.DataFrame({'generator': ['a'], 'value': [8.0]})},
                    {'cap': pl.DataFrame({'generator': ['b'], 'value': [8.0]})},
                    id='as many coordinates but other ones',
                ),
                pytest.param(
                    override(
                        UPDATE_ROLES,
                        [
                            {
                                'constraints': {
                                    'floor': {'dims': ['generator'], 'where': 'on > 0', 'expression': 'p >= 1'}
                                }
                            }
                        ],
                    ),
                    UPDATE_ROLE_DATA,
                    _roles(on=[0.0, 0.0]),
                    id='a flag the build settled in a constraint where',
                ),
                pytest.param(
                    override(
                        UPDATE_ROLES,
                        [
                            {
                                'parameters': {'lim': {'dims': ['generator'], 'missing': 'absent'}},
                                'constraints': {'each': {'dims': ['generator'], 'expression': 'p * lim <= cap'}},
                            }
                        ],
                    ),
                    UPDATE_ROLE_DATA | {'lim': pl.DataFrame({'generator': ['a'], 'value': [1.0]})},
                    _roles(cap=[8.0, 9.0]),
                    id='a number feeding a constraint an absence left a row out of',
                ),
            ],
        )
        def test_a_change_that_decides_which_coefficients_exist_builds_in_full(self, spliced, spec, data, change):
            with sps.build(spec, data) as model, sps.build(spec, data | change) as reference:
                model.update(change)
                _same_tables(model._built.tables, reference._built.tables)
            assert not spliced, 'a parameter that decides which coefficients exist was read again on the old indices'

        def test_a_coefficient_of_a_quadratic_constraint_builds_in_full_and_loads_again(self, spliced):
            """A quadratic row goes to a sink whole, coefficients and all, so none of them is read again or pushed."""
            pytest.importorskip('gurobipy', reason='only the gurobi sink takes a quadratic constraint')
            spec = override(
                UPDATE_ROLES, [{'constraints': {'meet': {'expression': 'sum(eff * p * p, over=generator) <= demand'}}}]
            )
            with (
                sps.build(spec, UPDATE_ROLE_DATA) as model,
                sps.build(spec, UPDATE_ROLE_DATA | _roles(eff=[0.5, 2.0])) as reference,
            ):
                model.solve(solver_name='gurobi')
                got = model.update(_roles(eff=[0.5, 2.0])).solve(solver_name='gurobi').objective
                _same_tables(model._built.tables, reference._built.tables)
                assert got == pytest.approx(reference.solve(solver_name='gurobi').objective, rel=1e-6), (
                    'a fresh build answers alike'
                )
                assert model.metrics().solver_instances == 2, 'a quadratic row whose coefficient changed was kept'
            assert not spliced, 'a quadratic row was read again on the old indices'

        def test_a_splice_reads_nothing_for_an_entry_without_an_index(self, monkeypatch):
            """A variable or constraint that holds nothing has no share to splice, so the splice queries none of it."""
            read: list[str] = []
            terms, columns = assembly.Assembly._lhs_minus_rhs, assembly.Assembly._bounds

            def spied_terms(self, name, *args, **kwargs):
                read.append(name)
                return terms(self, name, *args, **kwargs)

            def spied_columns(self, name, *args, **kwargs):
                read.append(name)
                return columns(self, name, *args, **kwargs)

            before = _by_g(floor=1.0, ceiling=5.0, cap=[2.0, 3.0])
            after = {'floor': _by_g(floor=0.5)['floor'], 'ceiling': _by_g(ceiling=9.0)['ceiling']}
            with sps.build(IDLE, before) as model:
                monkeypatch.setattr(assembly.Assembly, '_lhs_minus_rhs', spied_terms)
                monkeypatch.setattr(assembly.Assembly, '_bounds', spied_columns)
                model.update(after)
            assert not {'idle', 'unmet'} & set(read), f'the splice read {sorted(set(read))}, which hold no index'

        def test_a_row_with_no_variable_reports_its_constant_built_or_spliced(self, spliced):
            """A build left a row with no variable out of `constant_range`, and a splice of the same row reported it."""
            with (
                sps.build(NO_VARIABLE_LEFT, _no_variable_data(1.0)) as model,
                sps.build(NO_VARIABLE_LEFT, _no_variable_data(4.0)) as reference,
            ):
                model.update({'floor': _no_variable_data(4.0)['floor']})
                assert spliced, 'the constant changed alone, so the update spliced it'
                _same_diagnostics(model, reference, 'a row with no variable')
                assert reference.diagnostics().constant_range.to_dicts() == [
                    {'constraint': 'unmet', 'smallest': 4.0, 'largest': 4.0}
                ], 'the row reaches the solver, so its constant is in the range'

        @pytest.mark.parametrize('overrides', [pytest.param(v, id=k) for k, v in FLAGGED.items()])
        def test_a_flag_the_build_settled_builds_again_when_it_changes(self, overrides):
            """`on` drops from 1 to 0 at every generator, so the flag the build settled true and wrote out of its program now settles false."""
            spec = override(UPDATE_ROLES, [overrides])
            off = {'on': UPDATE_ROLE_DATA['on'].with_columns(pl.Series('value', [0.0, 0.0]))}
            with sps.build(spec, UPDATE_ROLE_DATA) as model, sps.build(spec, UPDATE_ROLE_DATA | off) as reference:
                model.update(off)
                _same_tables(model._built.tables, reference._built.tables)

    class TestWhatAReshapeRefuses:
        """Maps and models no build hands over, driven through `sinks.loaded`: each refusal loads the solver again."""

        @pytest.mark.parametrize(
            ('loaded_patch', 'patch', 'rows', 'columns'),
            [
                pytest.param(
                    {},
                    {'objective': {'sense': 'maximize'}, 'constraints': {'hi': None}},
                    [1],
                    None,
                    id='another-objective-sense',
                ),
                pytest.param(
                    {},
                    {
                        'variables': {'z': {'dims': [], 'bounds': {'lower': 0, 'upper': 4}}},
                        'constraints': {'hi': {'expression': 'y + z <= 5'}},
                    },
                    None,
                    [0, 1, 0],
                    id='a-column-named-twice-across-rows',
                ),
                pytest.param({}, {'constraints': {'lo': None}}, [1], None, id='a-row-of-another-comparison'),
                pytest.param(
                    {'variables': {'y': {'domain': 'integer'}}},
                    {'variables': {'y': {'domain': 'integer'}, 'z': {'dims': []}}},
                    None,
                    [1, 0, -1],
                    id='a-column-of-another-domain',
                ),
                pytest.param(
                    {'constraints': {'hi': {'expression': 'x <= 5'}}},
                    {'constraints': {'hi': {'expression': 'x + y <= 5'}}},
                    None,
                    None,
                    id='a-kept-row-that-gains-a-coefficient',
                ),
                pytest.param(
                    {'constraints': {'hi': {'expression': 'x <= 5'}}},
                    {'constraints': {'hi': {'expression': 'y <= 5'}}},
                    None,
                    None,
                    id='a-kept-row-on-another-column',
                ),
            ],
        )
        def test_a_reshape_the_models_disagree_on_loads_again(self, solver_name, loaded_patch, patch, rows, columns):
            """`hi` and `lo`, rows 0 and 1, hold `x` and `y` alike, so only what each case changes tells the models apart."""
            if solver_name not in RESHAPING:
                pytest.skip(f'{solver_name} never reshapes')
            base = named_spec('two_rows_alike')
            first, then = (
                _reshape_tables(override(base, [loaded_patch])),
                _reshape_tables(override(base, [loaded_patch, patch])),
            )
            current = sinks.loaded(None, solver_name, first)
            current.run(first)
            maps = [None if at is None else np.asarray(at, dtype=np.int64) for at in (rows, columns)]
            again = sinks.loaded(current, solver_name, then, None, *maps)
            fresh = sinks.loaded(None, solver_name, then)
            try:
                assert again is not current, 'the solver was loaded again rather than reshaped'
                assert again.run(then).objective == pytest.approx(fresh.run(then).objective), (
                    'and answers as a fresh load'
                )
            finally:
                again.close()
                fresh.close()

    class TestWhenTheSolverIsLoadedAgain:
        @pytest.mark.parametrize(
            ('moved', 'set_in_place'),
            [
                pytest.param(1, 1, id='one coefficient, set in place'),
                pytest.param(30, 0, id='every coefficient, passed with the model'),
            ],
        )
        def test_new_coefficients_on_the_loaded_highs_answer_as_a_fresh_build(self, monkeypatch, moved, set_in_place):
            """HiGHS takes a few new coefficients one call each, and many as the whole model again, and re-solves from the basis its last solve ended on."""
            import highspy

            set_one, run = highspy.Highs.changeCoeff, highspy.Highs.run
            calls: list[tuple[Any, ...]] = []
            started: list[bool] = []
            monkeypatch.setattr(highspy.Highs, 'changeCoeff', lambda h, *a: (calls.append(a), set_one(h, *a))[1])
            monkeypatch.setattr(highspy.Highs, 'run', lambda h: (started.append(h.getBasis().valid), run(h))[1])
            given, changed = _every_reach(0), {'reach': _every_reach(moved)['reach']}
            with sps.solve(UPDATE_REACH, given | changed) as reference, sps.build(UPDATE_REACH, given) as model:
                model.solve().close()
                updated = model.update(changed).solve()

                assert len(calls) == set_in_place, f'{moved} moved coefficients took {len(calls)} changeCoeff calls'
                assert started[-1], 'the re-solve started without the basis the last solve ended on'
                assert model.metrics().solver_instances == 1, 'new coefficients alone loaded the model again'
                assert updated.objective == pytest.approx(reference.objective, rel=1e-12), 'the optimum moved'
                assert updated.primal('p')['value'].to_list() == pytest.approx(
                    reference.primal('p')['value'].to_list(), rel=1e-12, abs=1e-12
                ), 'the update reached another vertex than a fresh build'

        def test_a_model_passed_again_after_rows_were_added_before_the_last_keeps_each_rows_basis_status(self):
            """HiGHS holds an added cut after `z_floor`'s rows; passed again in the build's order, each row keeps its status."""
            cuts = _floored_master_cuts
            with sps.build(FLOORED_MASTER, FLOORED_MASTER_FIRST | cuts(2)) as model:
                model.solve().close()
                model.update(cuts(3)).solve().close()
                before = model._solver.basis()
                assert before is not None, 'an LP solved to optimality holds a basis'
                model.update({'cut_slope': cuts(3, steeper=0.5)['cut_slope']})
                model._handoff('highs', None)
                kept = model._solver.basis()

                assert model.metrics().solver_instances == 1, 'new slopes alone loaded the model again'
                assert kept is not None, 'the model passed again dropped the basis'
                assert kept.rows.tolist() == before.rows.tolist(), "a row took another row's basis status"
                assert kept.columns.tolist() == before.columns.tolist(), "a column took another column's basis status"

        def test_a_model_passed_again_after_columns_were_added_in_place_keeps_each_columns_basis_status(
            self, monkeypatch
        ):
            """HiGHS holds columns an update added after its last; passed again in the build's order, each column keeps its status."""
            passes: list[int] = []
            real_pass = Highs._pass
            monkeypatch.setattr(
                Highs, '_pass', lambda self, h, tables: (passes.append(1), real_pass(self, h, tables))[1]
            )
            with sps.build(RESHAPED, RESHAPED_NUMBERS | _reshaped()) as model:
                model.solve().close()
                model.update(_reshaped(off=frozenset(list(SHORT_OF_G0)[::2]))).solve().close()
                assert model._solver._solver_columns is not None, 'the added columns stand after HiGHS last'
                before = model._solver.basis()
                assert before is not None, 'an LP solved to optimality holds a basis'
                passes.clear()
                share = RESHAPED_NUMBERS['share'].with_columns(pl.col('value') * 1.0001)
                model.update({'share': share})
                model._handoff('highs', None)
                kept = model._solver.basis()

                assert passes == [1], 'new shares on a third of the matrix pass the model again whole'
                assert model.metrics().solver_instances == 1, 'new shares alone loaded the model again'
                assert kept is not None, 'the model passed again dropped the basis'
                assert kept.columns.tolist() == before.columns.tolist(), "a column took another column's basis status"
                assert kept.rows.tolist() == before.rows.tolist(), "a row took another row's basis status"

        def test_a_mixed_integer_model_passed_again_is_handed_no_basis(self, monkeypatch):
            """A branch and bound holds no basis to set back, so the model passed again starts as a changeCoeff would."""
            import highspy

            run = highspy.Highs.run
            started: list[bool] = []
            monkeypatch.setattr(highspy.Highs, 'run', lambda h: (started.append(h.getBasis().valid), run(h))[1])
            given = KNAPSACK.sources
            heavier = {'weight': given['weight'].with_columns(pl.col('value') * 1.5)}
            with sps.solve(KNAPSACK.spec, given | heavier) as reference, sps.build(KNAPSACK.spec, given) as model:
                model.solve().close()
                updated = model.update(heavier).solve()

                assert not started[-1], 'a mixed-integer re-solve was handed a basis no solve left'
                assert model.metrics().solver_instances == 1, 'new weights alone loaded the model again'
                assert updated.objective == reference.objective, 'the optimum moved'

        def test_a_solve_on_each_solver_asking_for_other_options_loads_the_model_again(self, update_model, solver_name):
            """Options are recorded at the load, so they are part of what may be kept."""
            option = LIMITS[solver_name]
            update_model.solve(solver_name=solver_name, solver_options={option: 60.0})
            update_model.solve(solver_name=solver_name, solver_options={option: 120.0})
            assert update_model.metrics().solver_instances == 2, 'a solver told the first options cannot be told others'

            update_model.solve(solver_name=solver_name, solver_options={option: 120.0})
            assert update_model.metrics().solver_instances == 2, (
                'the same options ask for the model the solver already holds'
            )

        @pytest.mark.parametrize(
            ('edited', 'count'),
            [
                pytest.param({'variables': {'p': {'domain': 'integer'}}}, None, id='a variable type'),
                pytest.param(
                    {'constraints': {'meet': {'expression': 'sum(reach * p, over=plant) == demand'}}},
                    None,
                    id='a comparison',
                ),
                pytest.param({'objective': {'sense': 'maximize'}}, None, id='the sense'),
                pytest.param(None, 'column_count', id='the column count'),
                pytest.param(None, 'row_count', id='the row count'),
            ],
        )
        def test_the_digest_moves_where_no_rung_can_reach(self, edited, count):
            """A type, a comparison and the sense come from the YAML; the counts mark where one hashed vector ends."""
            tables = _reach_tables(UPDATE_REACH)
            if count is None:
                moved = _reach_tables(override(UPDATE_REACH, [edited]))
            else:
                moved = replace(tables, **{count: getattr(tables, count) + 1})
            assert moved.structure != tables.structure, (
                'a model a re-solve may not be pushed onto has to hash differently'
            )

        def test_a_pushed_update_pins_no_old_model(self, update_model):
            """The solver compares the incoming model's digest with the outgoing one's, not the model itself (#1608)."""
            update_model.solve()
            released = weakref.ref(update_model._built.tables.rows)
            update_model.update(_load(10.0, 20.0, 30.0, 40.0)).solve()
            gc.collect()
            assert released() is None, "the rebuilt-over model's rows are still reachable, so the solver kept a model"
            assert update_model.metrics().solver_instances == 1, 'a pushable update still takes the fast path'

        def test_a_push_that_raises_part_way_closes_and_drops_the_solver(self, monkeypatch, solver_name):
            """A solver whose push raised holds a stale copy, so it is closed once and the change undone pushes nothing."""
            member = SOLVERS[solver_name]
            push, close, closed = member._push, member.close, []

            def stop_after_one(self, tables, rows, cols, values):
                push(self, tables, rows[:1], cols[:1], values[:1])
                raise KeyboardInterrupt

            def counted(self):
                closed.append(self)
                close(self)

            with (
                sps.build(UPDATE_PER_ROW, UPDATE_ROLE_DATA) as model,
                sps.build(UPDATE_PER_ROW, UPDATE_ROLE_DATA) as fresh,
            ):
                model.solve(solver_name=solver_name)
                with monkeypatch.context() as patched:
                    patched.setattr(member, '_push', stop_after_one)
                    patched.setattr(member, 'close', counted)
                    with pytest.raises(KeyboardInterrupt):
                        model.update(_roles(eff=[2.0, 2.0])).solve(solver_name=solver_name)
                assert len(closed) == 1, 'the solver the push stopped on was closed once'
                got = model.update({'eff': UPDATE_ROLE_DATA['eff']}).solve(solver_name=solver_name).objective
                assert got == pytest.approx(fresh.solve(solver_name=solver_name).objective), (
                    'a fresh build answers alike'
                )

        def test_a_solve_that_is_never_rebuilt_never_hashes_the_model(self, update_model, monkeypatch):
            """One solve, no digest — the comparison it would feed does not exist (#1608)."""
            taken = _hashes(monkeypatch)
            update_model.solve()
            assert taken == [], (
                f'a first solve has nothing to compare against, so it hashed {len(taken)} time(s) for nothing'
            )

        def test_a_rebuild_takes_the_evidence_and_the_fast_path_still_holds(self, update_model, monkeypatch):
            """One digest per solve, and the fast path still holds (#1608)."""
            taken = _hashes(monkeypatch)
            update_model.solve()
            update_model.update(
                {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [10.0, 20.0, 30.0, 40.0]})}
            ).solve()
            assert update_model.metrics().solver_instances == 1, 'a pushable update still takes the fast path'
            assert len(taken) == 2, (
                f'two solves take two digests — the outgoing model at the rebuild and the incoming one at the '
                f'comparison — and not {len(taken)}'
            )

            update_model.update(
                {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [11.0, 21.0, 31.0, 41.0]})}
            ).solve()
            assert update_model.metrics().solver_instances == 1, 'and again'
            assert len(taken) == 3, f'each further solve adds one, not two: {len(taken)} after three solves'

        def test_solving_the_same_model_twice_keeps_it_without_a_rebuild_between(self, update_model, monkeypatch):
            """A second solve of an *unchanged* model still takes the fast path (#1608)."""
            taken = _hashes(monkeypatch)
            update_model.solve()
            update_model.solve()
            assert update_model.metrics().solver_instances == 1, 'and keeping it means not loading it twice'
            assert len(taken) == 2, f'the outgoing model and the incoming one, as ever, not {len(taken)}'

        def test_a_rebuild_leaves_the_held_solver_pinning_none_of_the_old_model(self, update_model):
            """What outlives a build is the digest, never the rows a new `load` replaces (#1608)."""
            update_model.solve()
            released = weakref.ref(update_model._built.tables.rows)
            update_model.update(
                {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [12.0, 22.0, 32.0, 42.0]})}
            )
            gc.collect()
            assert released() is None, (
                "the rebuilt-over model's rows are still reachable, so the solver kept a whole model"
            )

        def test_a_cost_falling_to_zero_shrinks_the_objective_and_keeps_the_solver(self):
            """The objective table may change height across an update, and the solver is not loaded again for it."""
            given = update_reach_sources()
            with sps.build(UPDATE_REACH, given) as model:
                model.solve()
                before = model._built.tables.obj.height
                assert model.metrics().solver_instances == 1, 'the first solve has nothing loaded to keep'

                zeroed = pl.DataFrame({'plant': UPDATE_PLANTS, 'value': [0.0, 2.0, 3.0, 4.0]})
                updated = model.update({'cost': zeroed}).solve()

                assert model._built.tables.obj.height == before - 1, (
                    'the zero cost should have left the objective table'
                )
                assert model.metrics().solver_instances == 1, (
                    'a cost is pushed, so a cost falling to zero may not reload'
                )

            with sps.build(UPDATE_REACH, {**given, 'cost': zeroed}) as fresh:
                assert updated.objective == fresh.solve().objective, (
                    'the pushed cost vector disagrees with the one a cold build hands over'
                )

        def test_a_quadratic_constraint_whose_linear_part_changed_loads_again(self):
            """A quadratic row goes to the solver whole, so a coefficient of its linear part loads the model again."""
            pytest.importorskip('gurobipy', reason='only the gurobi sink takes a quadratic constraint')
            spec = override(
                UPDATE_ROLES,
                [{'constraints': {'meet': {'expression': 'sum(eff * p + p * p, over=generator) >= demand'}}}],
            )
            changed = {'eff': UPDATE_ROLE_DATA['eff'].with_columns(pl.Series('value', [0.5, 4.0]))}
            with sps.build(spec, UPDATE_ROLE_DATA) as model, sps.build(spec, UPDATE_ROLE_DATA | changed) as reference:
                model.solve(solver_name='gurobi')
                got = model.update(changed).solve(solver_name='gurobi').objective
                assert got == pytest.approx(reference.solve(solver_name='gurobi').objective, rel=1e-6), (
                    'a fresh build answers alike'
                )
                assert model.metrics().solver_instances == 2, 'a quadratic row whose linear part changed was kept'

        @pytest.mark.parametrize(
            ('patch', 'change'),
            [
                pytest.param(
                    {'constraints': {'balance': {'where': 'on > 0'}}},
                    {'on': pl.DataFrame({'bus': ['n', 's'], 'value': [0.0, 1.0]})},
                    id='its-condition-moved',
                ),
                pytest.param(
                    {},
                    {'unit.bus': pl.DataFrame({'unit': ['u1', 'u2'], 'bus': ['s', 'n']})},
                    id='a-mapping-it-groups-a-variable-by-moved',
                ),
                pytest.param(
                    {
                        'parameters': {'load': None, 'cost': None},
                        'variables': {'p': None, 'x': {'dims': ['bus'], 'bounds': {'lower': 0}}},
                        'constraints': {
                            'balance': {'expression': 'x >= sum(cap, over=unit, by=unit[bus])'},
                            'reach': {'expression': 'sum(x, over=bus) >= lo'},
                        },
                        'objective': {'expression': 'sum(x)'},
                    },
                    {'unit.bus': pl.DataFrame({'unit': ['u1', 'u2'], 'bus': ['s', 'n']})},
                    id='a-mapping-it-groups-a-parameter-by-moved',
                ),
            ],
        )
        def test_a_constraint_beside_rows_an_update_added_builds_as_a_fresh_build(
            self, patch: dict[str, Any], change: dict[str, pl.DataFrame]
        ):
            """A rebuild that adds rows to `reach` takes `balance` only where nothing it reads moved."""
            spec = override(
                named_spec(
                    'update_mapped_onto_a_bus',
                    {
                        'dimensions': {'k': {'dtype': 'int'}},
                        'parameters': {'lo': {'dims': ['k']}, 'on': {'dims': ['bus']}, 'cap': {'dims': ['unit']}},
                        'constraints': {'reach': {'dims': ['k'], 'expression': 'sum(p, over=unit) >= lo'}},
                    },
                ),
                [patch],
            )
            first = {
                'unit': ['u1', 'u2'],
                'unit.bus': pl.DataFrame({'unit': ['u1', 'u2'], 'bus': ['n', 's']}),
                'cost': pl.DataFrame({'unit': ['u1', 'u2'], 'value': [1.0, 2.0]}),
                'cap': pl.DataFrame({'unit': ['u1', 'u2'], 'value': [1.0, 2.0]}),
                'bus': ['n', 's'],
                'load': pl.DataFrame({'bus': ['n', 's'], 'value': [3.0, 4.0]}),
                'on': pl.DataFrame({'bus': ['n', 's'], 'value': [1.0, 0.0]}),
            }
            first = {name: value for name, value in first.items() if name not in patch.get('parameters', {})}

            def reach(at: list[int]) -> dict[str, Any]:
                return {'k': at, 'lo': pl.DataFrame({'k': at, 'value': [1.0 + i for i in at]})}

            with (
                sps.build(spec, first | reach([0])) as model,
                sps.build(spec, first | change | reach([0, 1])) as reference,
            ):
                model.update(change | reach([0, 1]))
                _same_tables(model._built.tables, reference._built.tables)

        def test_a_quadratic_constraint_beside_rows_an_update_added_builds_as_a_fresh_build(self):
            """A rebuild takes a linear constraint whose reads did not move, and builds a quadratic one in full."""
            spec = override(
                QUADRATIC_ROW.spec,
                [
                    {
                        'dimensions': {'k': {'dtype': 'int'}},
                        'parameters': {'lo': {'dims': ['k']}},
                        'constraints': {'reach': {'dims': ['k'], 'expression': 'sum(p, over=g) >= lo'}},
                    }
                ],
            )

            def reach(at: list[int]) -> dict[str, Any]:
                return {'k': at, 'lo': pl.DataFrame({'k': at, 'value': [1.0 + i for i in at]})}

            with (
                sps.build(spec, QUADRATIC_ROW.sources | reach([0])) as model,
                sps.build(spec, QUADRATIC_ROW.sources | reach([0, 1])) as reference,
            ):
                model.update(reach([0, 1]))
                _same_tables(model._built.tables, reference._built.tables)

    class TestWhatAnUpdateReadsAgain:
        def test_an_update_of_a_constant_reads_no_coefficient_again(self, update_model, monkeypatch):
            """A parameter that scales no variable changes no coefficient, so the constraint that reads it hands over no linear term."""
            real = assembly.Assembly._linear_query
            handed: list[int] = []

            def spy(self, placement, linear):
                handed.append(len(linear))
                return real(self, placement, linear)

            monkeypatch.setattr(assembly.Assembly, '_linear_query', spy)
            update_model.update(
                {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [41.0, 81.0, 56.0, 96.0]})}
            )
            assert handed == [0], '`balance` reads `load` in its constant alone, and was handed no linear term'
