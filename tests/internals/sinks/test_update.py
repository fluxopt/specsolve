"""Re-solving one built model with new numbers: an update answers what a fresh build answers, on a kept solver or not.

`metrics().solver_instances` says which; the one case that is a build alone is in ``tests/test_update.py``.
"""

from __future__ import annotations

import gc
import re
import weakref
from dataclasses import replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import polars as pl
import pytest
from mathspec import override, to_spec
from polars.testing import assert_frame_equal

import specsolve as sps
from specsolve import _api, _encoding, _sources
from specsolve._engine import assembly
from specsolve._sinks import SOLVERS
from tests.helpers import SIMPLEX_ITERATIONS, named_spec, port_sources, same_build, same_tables
from tests.models import (
    DISPATCH_YAML,
    KNAPSACK,
    ONE_OF_EACH_ROLE,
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

#: A dispatch over ten snapshots in which every coefficient is `eff`, and the fuel of the cheap generators runs out.
DISPATCH_WITH_LOSSES = named_spec(
    'over_g_t',
    {
        'parameters': {'eff': {'dims': ['g', 't']}, 'price': {'dims': ['g']}, 'load': {'dims': ['t']}},
        'variables': {'x': None, 'p': {'dims': ['g', 't'], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {
            'balance': {'dims': ['t'], 'expression': 'sum(eff * p, over=g) >= load'},
            'fuel': {'dims': ['g'], 'expression': 'sum(eff * p, over=t) <= 45'},
        },
        'objective': {'sense': 'minimize', 'expression': 'sum(p * price)'},
    },
)
LOSSES = {
    'g': ['a', 'b', 'c'],
    't': list(range(10)),
    'eff': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [0.9, 0.8, 0.7]}).join(
        pl.DataFrame({'t': range(10)}), how='cross'
    ),
    'price': pl.DataFrame({'g': ['a', 'b', 'c'], 'value': [1.0, 2.0, 4.0]}),
    'load': pl.DataFrame({'t': range(10), 'value': [4.0 + 1.3 * t for t in range(10)]}),
}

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
    pytest.param('reach', _reach('cd', 'ab'), True, id='a coefficient changed column'),
    pytest.param('knapsack', {'capacity': pl.DataFrame({'value': [9.0]})}, True, id='integer'),
]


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


#: Three hours, and a variable over them that a parameter caps.
HOURS = pl.Series('t', [datetime(2030, 1, 1, hour) for hour in range(3)])
CAPPED_HOURS = named_spec(
    'over_t_datetime', {'parameters': {'cap': {'dims': ['t']}}, 'variables': {'x': {'bounds': {'upper': 'cap'}}}}
)


class Rung(NamedTuple):
    """One row of the update table: which model, what changes, what may be kept."""

    model: str
    change: dict[str, pl.DataFrame]
    keeps_the_solver: bool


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
        Rung('dispatch', {'p_max': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [100.0, 60.0, 0.0]})}, False),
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
            True,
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
            True,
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
def built(monkeypatch) -> list[str]:
    """The name of each variable and constraint built, and ``objective``, in the order an update built them; empty it after the first build."""
    names: list[str] = []
    for method in ('_build_variable', '_build_constraint', '_build_objective'):
        real = getattr(assembly.Assembly, method)

        def spied(self, *args, real=real):
            names.append(args[0] if len(args) == 2 else 'objective')
            return real(self, *args)

        monkeypatch.setattr(assembly.Assembly, method, spied)
    return names


def _other(rng: np.random.Generator, value: Any) -> Any:
    """*value* as another source: numbers doubled, some tripled or zero, a flag flipped, rows gone or shuffled, or a label gone or moved."""
    if isinstance(value, pl.DataFrame) and value.height:
        some, dtype = pl.Series(rng.random(value.height) < 0.3), value.schema.get('value')
        if dtype == pl.Boolean:
            return value.with_columns(pl.col('value') ^ some)
        kind = rng.choice(['doubled', 'some tripled', 'some zero', 'rows gone', 'shuffled'])
        if dtype is not None and dtype.is_numeric() and kind in {'doubled', 'some tripled', 'some zero'}:
            times = {'doubled': pl.lit(2), 'some tripled': pl.when(some).then(3).otherwise(1)}
            by = times.get(kind, pl.when(some).then(0).otherwise(1))
            return value.with_columns((pl.col('value') * by).cast(dtype))
        if kind == 'rows gone':
            return value.filter(pl.Series(rng.random(value.height) > 0.15))
        return value.sample(fraction=1.0, shuffle=True, seed=int(rng.integers(1_000_000)))
    if isinstance(value, list | range) and len(value) > 1:
        labels = list(value)
        return labels[:-1] if rng.random() < 0.5 else labels[1:] + labels[:1]
    return value


COEFFICIENT = 'sum(eff * p, over=generator) >= demand'

IDLE = named_spec('update_idle')

#: `x` summed over the labels each zone has.
PER_ZONE = named_spec(
    'over_g',
    {
        'dimensions': {'z': {'dtype': 'str'}},
        'mappings': {'g': {'z': {'dim': 'z'}}},
        'parameters': {'limit': {'dims': ['z']}},
        'constraints': {'zone': {'dims': ['z'], 'expression': 'sum(x, over=g, by=g[z]) >= limit'}},
    },
)

#: `x` is built after `y` where the data leaves its condition a reason to read `y`.
X_AFTER_Y = named_spec(
    'over_g',
    {
        'parameters': {'on': {'dims': ['g']}},
        'variables': {
            'x': {'where': 'on > 0 or y'},
            'y': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 5}},
        },
        'constraints': {'link': {'dims': ['g'], 'expression': 'x + y >= 1'}},
    },
)

#: `a` and `b` share nothing but the labels and the objective, and `on` picks the coordinates of `a` alone.
TWO_APART = named_spec(
    'over_g',
    {
        'parameters': {'on': {'dims': ['g']}, 'cap': {'dims': ['g']}},
        'variables': {
            'x': None,
            'a': {'dims': ['g'], 'where': 'on > 0', 'bounds': {'lower': 0, 'upper': 10}},
            'b': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
        },
        'constraints': {
            'over_a': {'dims': [], 'expression': 'sum(a, over=g) <= 7'},
            'over_b': {'dims': ['g'], 'expression': '2 * b <= cap'},
        },
        'objective': {'sense': 'maximize', 'expression': 'sum(a) + sum(b)'},
    },
)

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


def _reach_tables(spec: Any) -> Any:
    with sps.build(spec, update_reach_sources()) as built:
        return built._built.tables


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


def _same_words(line: str, other: str) -> bool:
    """Whether two lines of an LP file have the same words, a number within 1e-12 relative of the other's."""

    def same(word: str, there: str) -> bool:
        try:
            return float(word) == pytest.approx(float(there), rel=1e-12, abs=0.0)
        except ValueError:
            return word == there

    words, others = line.split(), other.split()
    return len(words) == len(others) and all(map(same, words, others))


def _first_difference(got: Any, expected: Any, path: Path) -> str | None:
    """The first line where the files *got* and *expected* write part, or ``None`` where they write the same file up to the last bits of a number."""
    got.write(path / 'got.lp')
    expected.write(path / 'expected.lp')
    lines = [(path / name).read_text().splitlines() for name in ('got.lp', 'expected.lp')]
    for number, (a, b) in enumerate(zip(*lines, strict=False), start=1):
        if a != b and not _same_words(a, b):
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

        @pytest.mark.parametrize('seed', range(2))
        def test_a_walk_of_any_changes_builds_what_a_fresh_build_does(self, port, seed):
            """Five updates of a ported model, each of up to three sources and of any kind, build or refuse what a fresh build does."""
            rng, spec = np.random.default_rng(seed), to_spec(port['spec']).expand()
            first = _declared(port_sources(port['name']), spec.program)
            given, model = dict(first), sps.build(spec, first)
            for _ in range(5):
                names = rng.choice(sorted(first), size=min(3, len(first)), replace=False)
                change = {n: first[n] if rng.random() < 0.35 else _other(rng, given[n]) for n in names}
                try:
                    fresh = sps.build(spec, given | change)
                except sps.errors.SpecsolveError as refusal:
                    with pytest.raises(type(refusal), match=f'^{re.escape(str(refusal))}$'):
                        model.update(change)
                    model = sps.build(spec, given)
                    continue
                given |= change
                model.update(change)
                with fresh:
                    same_build(model, fresh)
            model.close()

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
                assert model.metrics().solver_instances == 1, 'the new rows go into the model the solver holds'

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
        """New numbers at the coordinates they had are read where the entry stands, and the entries they do not reach are kept."""

        @pytest.mark.parametrize(
            ('entries', 'change', 'rebuilt', 'loads'),
            [
                pytest.param({}, {'cap': [8.0, 9.0]}, [], 1, id='a bound'),
                pytest.param({}, {'demand': [5.0]}, [], 1, id='a constant'),
                pytest.param({}, {'price': [3.0, 1.0]}, [], 1, id='a cost'),
                pytest.param({}, {'price': [0.0, 2.0]}, [], 1, id='a cost falling to zero'),
                pytest.param(
                    {'constraints': {'meet': {'expression': COEFFICIENT}}},
                    {'eff': [0.5, 2.0]},
                    [],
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
                    [],
                    1,
                    id='a coefficient to zero before another constraint',
                ),
                pytest.param(
                    {'constraints': {'meet': {'expression': 'sum(p / eff, over=generator) >= demand'}}},
                    {'eff': [0.5, 2.0]},
                    ['meet'],
                    1,
                    id='a divisor',
                ),
                pytest.param(
                    {'variables': {'p': {'where': 'on > 0'}}},
                    {'on': [0.0, 1.0]},
                    ['p', 'meet', 'objective'],
                    2,
                    id='a variable where',
                ),
                pytest.param(
                    {'variables': {'p': {'where': 'on > 0'}}},
                    {'on': [3.0, 4.0]},
                    [],
                    1,
                    id='a variable where that holds as before',
                ),
                pytest.param(
                    {'variables': {'p': {'where': 'on > cap'}}},
                    {'on': [30.0, 0.5]},
                    ['p', 'meet', 'objective'],
                    1,
                    id='a variable where over two parameters, which adds a column',
                ),
                pytest.param(
                    {'constraints': {'meet': {'where': 'demand > 10'}}},
                    {'demand': [15.0]},
                    ['meet'],
                    1,
                    id='a constraint where, which adds a row',
                ),
                pytest.param(
                    {'parameters': {'cap': {'missing': 'absent'}}},
                    {'cap': pl.DataFrame({'generator': ['a'], 'value': [8.0]})},
                    ['p'],
                    1,
                    id='fewer coordinates',
                ),
                pytest.param({}, {'generator': UPDATE_ROLE_GENERATORS}, [], 1, id='the labels a dimension has'),
                pytest.param(
                    {},
                    {'generator': UPDATE_ROLE_GENERATORS[::-1]},
                    ['p', 'objective'],
                    1,
                    id='a dimension in another order, so what is over it lists other coordinates',
                ),
            ],
        )
        def test_an_entry_is_built_again_only_where_its_coordinates_or_coefficients_may_be_others(
            self, built, entries, change, rebuilt, loads
        ):
            """An entry nothing changed for is kept, and one whose numbers are linear in what changed takes the new ones where it stands."""
            spec = override(UPDATE_ROLES, [entries])
            new = {
                name: _roles(**{name: value})[name]
                if name in UPDATE_ROLES.parameters and isinstance(value, list)
                else value
                for name, value in change.items()
            }
            with sps.build(spec, UPDATE_ROLE_DATA) as model, sps.build(spec, UPDATE_ROLE_DATA | new) as reference:
                model.solve()
                built.clear()
                model.update(new)
                assert built == rebuilt, 'the entries built again, variables first'
                same_tables(model._built.tables, reference._built.tables)
                assert model.solve().objective == pytest.approx(reference.solve().objective), (
                    'a fresh build answers alike'
                )
                assert model.metrics().solver_instances == loads, f'loaded {model.metrics().solver_instances} times'

        def test_coefficient_changes_too_small_to_push_are_pushed_once_they_add_up(self):
            """Each step is below the tolerance, so it is compared with what the solver holds, not with the step before (#2493)."""
            spec = override(UPDATE_ROLES, [{'constraints': {'meet': {'expression': COEFFICIENT}}}])
            with sps.build(spec, UPDATE_ROLE_DATA) as model:
                model.solve()
                for step in range(1, 51):
                    asked = [0.5 * (1 + step * 1e-13), 2.0 * (1 + step * 1e-13)]
                    model.update(_roles(eff=asked)).solve()
                held = np.sort(np.asarray(model._solver.handle.getLp().a_matrix_.value_))
                assert np.abs(held / asked - 1).max() <= 1.1e-12, 'the solver holds what was asked, up to the tolerance'

        def test_a_change_too_small_to_push_still_adds_up_where_another_coefficient_is_pushed(self):
            """The first coefficient moves too little to push and the second enough, and only the second is new to the solver (#2507)."""
            labels = list(range(40))

            def least(step: int) -> dict[str, object]:
                numbers = [1 + step * 1e-13, 1.0 + step, *[1.0] * 38]
                return {'least': pl.DataFrame({'g': labels, 'value': numbers})}

            spec = named_spec('update_at_least', {'constraints': {'atleast': {'expression': 'least * x >= 1'}}})
            with sps.build(spec, {'g': labels} | least(0)) as model:
                model.solve()
                for step in range(1, 51):
                    model.update(least(step)).solve()
                held = model._solver.handle.getLp().a_matrix_.value_[0]
                assert held == pytest.approx(1 + 50e-13, rel=1.1e-12, abs=0), 'within the tolerance of what was asked'

        def test_a_change_of_numbers_alone_hands_over_what_a_fresh_build_does(self, port):
            """Each real-valued parameter of a port, its numbers changed twice, gives a fresh build's tables and diagnostics, whichever way the updates went."""
            if port['name'] in TOO_SLOW_TO_RESCALE:
                pytest.skip(f'{port["name"]} is too slow to rescale — see TOO_SLOW_TO_RESCALE')
            spec = to_spec(port['spec']).expand()
            given = _declared(port_sources(port['name']), spec.program)
            with sps.build(spec, given) as model:
                for name, value in given.items():
                    if not (isinstance(value, pl.DataFrame) and value.schema.get('value') == pl.Float64):
                        continue
                    first = {name: value.with_columns(pl.col('value') * 1.5 + 0.75)}
                    change = {name: value.with_columns(pl.col('value') * 1.25 + 0.5)}
                    try:
                        reference = sps.build(spec, given | change)
                    except sps.errors.SpecsolveError:
                        continue
                    with reference:
                        model.update(first).update(change)
                        same_build(model, reference)
                    model.update({name: value})

        @pytest.mark.parametrize(
            ('spec', 'data', 'change', 'rebuilt'),
            [
                pytest.param(
                    CASES_ON_A_VARIABLE,
                    {'t': [0, 1, 2, 3], 'flag': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [True, False, True, False]})},
                    {'flag': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [False, False, True, True]})},
                    ['under'],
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
                    ['link'],
                    id='a shift offset',
                ),
            ],
        )
        def test_a_parameter_that_picks_which_coefficients_exist_builds_its_constraint_again(
            self, built, spec, data, change, rebuilt
        ):
            """A `cases:` condition over variables, or a shift's named offset, decides which coefficients exist without scaling a variable."""
            with sps.build(spec, data) as model, sps.build(spec, data | change) as reference:
                built.clear()
                model.update(change)
                assert built == rebuilt, 'only the entry the change can place elsewhere'
                same_tables(model._built.tables, reference._built.tables)

    class TestAChangeOfCoordinates:
        @pytest.mark.parametrize(
            ('patch', 'rebuilt'),
            [
                pytest.param({}, ['a', 'over_a', 'objective'], id='a constraint reads the variable'),
                pytest.param({'constraints': {'over_a': None}}, ['a', 'objective'], id='no constraint reads it'),
            ],
        )
        def test_an_entry_that_reads_none_of_them_is_kept_and_renumbered(self, built, patch, rebuilt):
            """A mask that drops a column of `a` builds what reads `a` again; `b` and its row are kept, one column further up."""
            spec, first = override(TWO_APART, [patch]), _by_g(on=[1.0, 1.0], cap=[4.0, 5.0])
            change = {'on': _by_g(on=[0.0, 1.0])['on']}
            with sps.build(spec, first) as model, sps.build(spec, first | change) as fresh:
                model.solve()
                built.clear()
                model.update(change)
                assert built == rebuilt, '`b` and `over_b` read neither `on` nor `a`'
                same_build(model, fresh)
                assert model.solve().objective == pytest.approx(fresh.solve().objective), 'a fresh build answers alike'

        @pytest.mark.parametrize(
            ('patch', 'rebuilt'),
            [
                pytest.param({}, ['zone'], id='a sum'),
                pytest.param(
                    {'constraints': {'north': {'dims': ['g'], 'where': "g[z] == 'n'", 'expression': 'x <= 7'}}},
                    ['north', 'zone'],
                    id='a condition as well',
                ),
                pytest.param(
                    {'constraints': {'each': {'dims': ['g'], 'expression': 'x <= at(limit, by=g[z])'}}},
                    ['each', 'zone'],
                    id='a parameter read through it as well',
                ),
                pytest.param(
                    {
                        'dimensions': {'h': {'alias': 'g'}},
                        'variables': {'w': {'dims': ['h'], 'bounds': {'lower': 0, 'upper': 1}}},
                        'constraints': {'other': {'dims': ['z'], 'expression': 'sum(w, over=h, by=h[z]) <= limit'}},
                    },
                    ['other', 'zone'],
                    id='an alias, whose own variable does not read it',
                ),
            ],
        )
        def test_a_label_that_maps_to_another_builds_only_what_reads_the_mapping_again(self, built, patch, rebuilt):
            """A constraint that sums over a mapping has other coefficients once a label maps elsewhere, though no parameter changed, and `x` over its subject has none."""
            spec = override(PER_ZONE, [patch]) if patch else PER_ZONE
            limit = pl.DataFrame({'z': ['n', 's'], 'value': [1.0, 2.0]})
            first = {
                'g': ['a', 'b'],
                'z': ['n', 's'],
                'limit': limit,
                'g.z': pl.DataFrame({'g': ['a', 'b'], 'z': ['n', 's']}),
            }
            change = {'g.z': pl.DataFrame({'g': ['a', 'b'], 'z': ['s', 'n']})}
            with sps.build(spec, first) as model, sps.build(spec, first | change) as fresh:
                built.clear()
                model.update(change)
                assert built == rebuilt, 'the constraints that read the mapping, by name'
                same_tables(model._built.tables, fresh._built.tables)

        def test_variables_that_swap_places_leave_no_row_in_the_old_order(self):
            """While `on` holds everywhere, `x` reads no `y` and is built first; once it does not, `y` is, though both keep their coordinates."""
            first, change = _by_g(on=[1.0, 1.0]), {'on': _by_g(on=[1.0, 0.0])['on']}
            with sps.build(X_AFTER_Y, first) as model, sps.build(X_AFTER_Y, first | change) as fresh:
                assert list(model._built.variables) == ['x', 'y'], 'the order they are declared in'
                model.update(change)
                assert list(model._built.variables) == ['y', 'x'], '`x` after the variable its condition reads'
                same_tables(model._built.tables, fresh._built.tables)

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
                expected = 1 if rung.keeps_the_solver else 2
                assert seen.solves == 2, 'both solves are counted whichever path each took'
                assert seen.solver_instances == expected, (
                    'an update that keeps every solver index pushes values onto the loaded solver; '
                    'one that moves a solver index has to load the model again'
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

    class TestWhatAnUpdateReadsAgain:
        @pytest.mark.parametrize(
            ('change', 'checked'),
            [
                pytest.param(
                    {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [41.0, 81.0, 56.0, 96.0]})},
                    {'load'},
                    id='a parameter alone',
                ),
                pytest.param({'snapshot': UPDATE_SNAPSHOTS}, {'load'}, id='the labels a dimension has'),
                pytest.param(
                    {
                        'snapshot': UPDATE_SNAPSHOTS[:3],
                        'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS[:3], 'value': [41.0, 81.0, 56.0]}),
                    },
                    {'load'},
                    id='a dimension and the parameter over it',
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
            """A parameter whose own source and whose dimensions' labels an update leaves alone is neither shaped nor checked again, and nor is one at the coordinates it had."""
            if len(change) == 1:
                checked = set()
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
            """A dimension file rewritten in place and passed again is read, where `cost` and `p_max` kept the old labels."""
            path = tmp_path / 'generator.parquet'
            pl.DataFrame({'generator': UPDATE_GENERATORS}).write_parquet(path)
            with sps.build(
                DISPATCH_YAML, update_sources() | {'snapshot': UPDATE_SNAPSHOTS, 'generator': path}
            ) as model:
                pl.DataFrame({'generator': ['wind', 'gas']}).write_parquet(path)
                with pytest.raises(sps.errors.DataError, match="parameter 'cost' has value"):
                    model.update({'generator': path} | _load(41.0, 81.0, 56.0, 96.0))

        @pytest.mark.parametrize(
            'patch',
            [
                pytest.param({'constraints': {'atleast': {'expression': 'x >= least + p / q'}}}, id='constraint'),
                pytest.param({'objective': {'expression': 'sum(x) + p / q'}}, id='objective'),
            ],
        )
        def test_an_update_whose_constant_overflows_is_refused_as_a_fresh_build_refuses_it(self, patch):
            """1 / 1e-200 is finite and 1e200 / 1e-200 is not (#2507)."""
            quotient = {'parameters': {'p': {'dims': []}, 'q': {'dims': []}}}
            sources = {'g': [0, 1], 'least': pl.DataFrame({'g': [0, 1], 'value': [1.0, 2.0]}), 'p': 1.0, 'q': 1e-200}
            with (
                sps.build(named_spec('update_at_least', quotient, patch), sources) as model,
                pytest.raises(sps.errors.DataError, match="not finite where the model divides by 'q'"),
            ):
                model.update({'p': 1e200})

        def test_an_update_of_a_dimension_checks_the_members_under_its_alias_again(self):
            """cover is over start, an alias of snapshot, so its tuples hold labels that snapshot no longer has (#2507)."""
            sources = {
                'snapshot': [0, 1],
                'plant': ['a', 'b'],
                'cover': pl.DataFrame({'start': [0, 1], 'plant': ['a', 'b']}),
            }
            with (
                sps.build(named_spec('update_members_over_an_alias'), sources) as model,
                pytest.raises(
                    sps.errors.DataError, match=r"'cover' has value.* in 'start' that are not 'start' labels"
                ),
            ):
                model.update({'snapshot': [2, 3]})

        def test_an_update_of_a_dimension_checks_a_parameter_over_its_alias_again(self):
            """cap is over h, an alias of g, so its rows are at labels that g no longer has (#2507)."""
            over_the_alias = {'dimensions': {'h': {'alias': 'g'}}, 'parameters': {'cap': {'dims': ['h']}}}
            sources = {
                'g': [0, 1],
                'least': pl.DataFrame({'g': [0, 1], 'value': [1.0, 2.0]}),
                'cap': pl.DataFrame({'h': [0, 1], 'value': [3.0, 4.0]}),
            }
            with (
                sps.build(named_spec('update_at_least', over_the_alias), sources) as model,
                pytest.raises(sps.errors.DataError, match="parameter 'cap' has value"),
            ):
                model.update({'g': [2, 3], 'least': pl.DataFrame({'g': [2, 3], 'value': [1.0, 2.0]})})

        @pytest.mark.parametrize(
            ('spec', 'data', 'change'),
            [
                pytest.param(
                    named_spec('update_at_least', {'parameters': {'least': {'dtype': 'int'}}}),
                    {'g': [0, 1], 'least': pl.DataFrame({'g': [0, 1], 'value': [1, 2]})},
                    {'least': pl.DataFrame({'g': [0, 1], 'value': [1.5, 2.5]})},
                    id='fractions-for-whole-numbers',
                ),
                pytest.param(
                    named_spec('update_at_least'),
                    {'g': [0, 1], 'least': pl.DataFrame({'g': [0, 1], 'value': [1.0, 2.0]})},
                    {'least': pl.DataFrame({'g': [0, 1], 'least': [1.0, 2.0]})},
                    id='no-value-column',
                ),
                pytest.param(
                    named_spec(
                        'over_t',
                        {'variables': {'x': {'bounds': {'upper': 'cap'}}}, 'parameters': {'cap': {'dims': []}}},
                    ),
                    {'t': [0, 1], 'cap': pl.DataFrame({'value': [1.0]})},
                    {'cap': pl.DataFrame({'value': [1.0, 2.0]})},
                    id='a-second-row-over-no-dimension',
                ),
                pytest.param(
                    CAPPED_HOURS,
                    {'t': HOURS, 'cap': pl.DataFrame({'t': HOURS, 'value': [1.0, 2.0, 3.0]})},
                    {'cap': pl.DataFrame({'t': HOURS.cast(pl.Int64), 'value': [4.0, 5.0, 6.0]})},
                    id='hours-as-numbers',
                ),
                pytest.param(
                    CAPPED_HOURS,
                    {'t': HOURS, 'cap': pl.DataFrame({'t': HOURS, 'value': [1.0, 2.0, 3.0]})},
                    {
                        't': HOURS[:2].dt.replace_time_zone('UTC'),
                        'cap': pl.DataFrame({'t': HOURS, 'value': [4.0, 5.0, 6.0]}),
                    },
                    id='hours-on-the-clock-there-was',
                ),
            ],
        )
        def test_a_table_that_brings_more_than_new_numbers_is_refused_as_a_fresh_build_refuses_it(
            self, spec, data, change
        ):
            """Each lists the coordinates there were, or as many, and is no table of new numbers alone (#2511)."""
            with pytest.raises(sps.errors.DataError) as fresh:
                sps.build(spec, data | change)
            with sps.build(spec, data) as model, pytest.raises(sps.errors.DataError) as updated:
                model.update(change)
            assert str(updated.value) == str(fresh.value), 'the update refuses what a fresh build refuses, in its words'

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
            """A dimension file rewritten in place is read once it is passed again, where `cost` and `p_max` kept the old labels' type."""
            path = tmp_path / 'generator.parquet'
            pl.DataFrame({'generator': UPDATE_GENERATORS}).write_parquet(path)
            data = update_sources() | {'snapshot': UPDATE_SNAPSHOTS, 'generator': path}
            load = pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [41.0, 81.0, 56.0, 96.0]})
            with sps.build(DISPATCH_YAML, data) as model:
                pl.DataFrame({'generator': labels}).write_parquet(path)
                if refusal is not None:
                    with pytest.raises(sps.errors.DataError, match=refusal):
                        model.update({'generator': path, 'load': load})
                    return
                with sps.build(DISPATCH_YAML, data | {'load': load}) as fresh:
                    expected = fresh.solve().objective
                assert model.update({'generator': path, 'load': load}).solve().objective == pytest.approx(expected), (
                    'as a fresh build answers'
                )

        def test_an_update_moves_labels_too_large_for_a_signed_integer(self):
            """Labels past 2**63 are valid in a UInt64 column, and an update to others of them answers (#2507)."""

            def sources(first: int) -> dict[str, object]:
                labels = pl.Series('g', [first, first + 4096], dtype=pl.UInt64)
                return {'g': labels, 'least': pl.DataFrame({'g': labels, 'value': [1.0, 2.0]})}

            with sps.build(named_spec('update_at_least'), sources(2**63)) as model:
                assert model.update(sources(2**63 + 8192)).solve().objective == pytest.approx(3.0), (
                    'the least at each label, 1 and 2'
                )

        def test_a_parameter_of_words_is_answered_as_a_fresh_build_answers_it(self):
            """`kind` holds no number, which the check of new numbers read as one (#2511)."""
            words = {
                'parameters': {'kind': {'dims': ['g'], 'dtype': 'str'}},
                'constraints': {'atleast': {'where': "kind == 'firm'"}},
            }
            spec = named_spec('update_at_least', words)
            data = {'g': [0, 1], 'least': pl.DataFrame({'g': [0, 1], 'value': [1.0, 2.0]})}
            kinds = [
                {'kind': pl.DataFrame({'g': [0, 1], 'value': kinds})} for kinds in (['firm', 'idle'], ['idle', 'firm'])
            ]
            with sps.build(spec, data | kinds[0]) as model, sps.build(spec, data | kinds[1]) as fresh:
                same_tables(model.update(kinds[1])._built.tables, fresh._built.tables)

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

        @pytest.mark.parametrize(
            ('kinds', 'cap'),
            [
                pytest.param(['solar', 'solar', 'solar'], None, id='a missing row more'),
                pytest.param(['solar', 'wind', 'solar'], 6.0, id='the missing row elsewhere, and new values'),
                pytest.param(['solar', 'wind', 'wind'], 6.0, id='a missing row less, and new values'),
            ],
        )
        def test_a_mapping_that_fills_other_rows_is_answered_as_a_fresh_build_answers_it(self, kinds, cap):
            """`cap` lists the coordinates it did while `kind` fills others, and an update took its numbers for those of the rows it had (#2507)."""
            spec = named_spec('missing_by_kind')
            given = {'g': ['a', 'b', 'c'], 'kind': ['solar', 'wind'], 'cap': pl.DataFrame({'g': ['a'], 'value': [5.0]})}
            data = given | {'g.kind': pl.DataFrame({'g': given['g'], 'kind': ['solar', 'solar', 'wind']})}
            change = {'g.kind': pl.DataFrame({'g': given['g'], 'kind': kinds})}
            change |= {} if cap is None else {'cap': pl.DataFrame({'g': ['a'], 'value': [cap]})}
            with sps.build(spec, data) as model, sps.build(spec, data | change) as fresh:
                model.update({'cap': pl.DataFrame({'g': ['a'], 'value': [5.5]})}).update({'cap': given['cap']})
                model.update(change)
                same_tables(model._built.tables, fresh._built.tables)

        def test_a_written_file_follows_the_update(self, update_model, tmp_path):
            """`write` reads the built model, so it reads the updated one."""
            update_model.write(tmp_path / 'before.lp')
            update_model.update({'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [7.0, 7.0, 7.0, 7.0]})})
            update_model.write(tmp_path / 'after.lp')

            after = (tmp_path / 'after.lp').read_text()
            assert (tmp_path / 'before.lp').read_text() != after
            assert '7' in after

    class TestAChangeOfNumbersAlone:
        """New numbers at the coordinates they had are read where the entry stands, and the entries they do not reach are kept."""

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
                pytest.param(
                    named_spec(
                        'update_at_least',
                        {
                            'parameters': {'share': {'dims': ['g'], 'missing': 0}},
                            'expressions': {'shared': 'sum(share * x, over=g)'},
                        },
                    ),
                    {
                        'g': [0, 1],
                        'least': pl.DataFrame({'g': [0, 1], 'value': [1.0, 2.0]}),
                        'share': pl.DataFrame({'g': [0, 1], 'value': [1.0, 1.0]}),
                    },
                    {'share': pl.DataFrame({'g': [1], 'value': [1.0]})},
                    [{'constraint': 'atleast', 'smallest': 1.0, 'largest': 2.0}],
                    id='a-parameter-no-entry-reads-is-short-of-a-row',
                ),
            ],
        )
        def test_an_update_reports_what_a_build_does(self, built, spec, before, after, constant_range):
            """A row with no variable is in `constant_range`, and an entry that holds nothing has no share to read again."""
            with sps.build(spec, before) as model, sps.build(spec, before | after) as reference:
                built.clear()
                model.update(after)
                assert not built, 'the numbers changed alone, so no entry was built again'
                same_tables(model._built.tables, reference._built.tables)
                got, want = model.diagnostics(), reference.diagnostics()
                for table in ('omissions', 'sparse_parameters', 'coefficient_range', 'bound_range', 'constant_range'):
                    assert_frame_equal(getattr(got, table), getattr(want, table), rel_tol=1e-12, abs_tol=0.0)
                assert want.constant_range.to_dicts() == constant_range, 'every row the solver gets'

        @pytest.mark.parametrize(
            ('spec', 'data', 'change', 'rebuilt'),
            [
                pytest.param(
                    SHIFT_BY_A_PARAMETER,
                    {'g': ['a', 'b'], 't': [0, 1, 2], 'lead': pl.DataFrame({'g': ['a', 'b'], 'value': [1, 1]})},
                    {'lead': pl.DataFrame({'g': ['a', 'b'], 'value': [0, 1]})},
                    ['link'],
                    id='a shift offset',
                ),
                pytest.param(
                    override(UPDATE_ROLES, [{'parameters': {'cap': {'missing': 'absent'}}}]),
                    UPDATE_ROLE_DATA | {'cap': pl.DataFrame({'generator': ['a'], 'value': [8.0]})},
                    {'cap': pl.DataFrame({'generator': ['b'], 'value': [8.0]})},
                    ['p'],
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
                    ['floor'],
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
                    [],
                    id='a number feeding a constraint an absence left a row out of',
                ),
            ],
        )
        def test_an_entry_whose_coordinates_may_be_others_is_built_again(self, built, spec, data, change, rebuilt):
            with sps.build(spec, data) as model, sps.build(spec, data | change) as reference:
                built.clear()
                model.update(change)
                assert built == rebuilt, 'only the entry the change can place elsewhere'
                same_tables(model._built.tables, reference._built.tables)

        def test_a_coefficient_of_a_quadratic_constraint_is_read_again_and_loads_again(self, built):
            """A quadratic row goes to a sink whole, coefficients and all, so none of them is pushed."""
            pytest.importorskip('gurobipy', reason='only the gurobi sink takes a quadratic constraint')
            spec = override(
                UPDATE_ROLES, [{'constraints': {'meet': {'expression': 'sum(eff * p * p, over=generator) <= demand'}}}]
            )
            with (
                sps.build(spec, UPDATE_ROLE_DATA) as model,
                sps.build(spec, UPDATE_ROLE_DATA | _roles(eff=[0.5, 2.0])) as reference,
            ):
                model.solve(solver_name='gurobi')
                built.clear()
                got = model.update(_roles(eff=[0.5, 2.0])).solve(solver_name='gurobi').objective
                same_tables(model._built.tables, reference._built.tables)
                assert got == pytest.approx(reference.solve(solver_name='gurobi').objective, rel=1e-6), (
                    'a fresh build answers alike'
                )
                assert model.metrics().solver_instances == 2, 'a quadratic row whose coefficient changed was kept'
                assert built == ['meet'], (
                    'no map gives the coefficient of a product of two variables, so the row is built again'
                )

        def test_an_update_reads_nothing_for_an_entry_without_an_index(self, monkeypatch):
            """A variable or constraint that holds nothing has no share to read again, so an update queries none of it."""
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
            assert not {'idle', 'unmet'} & set(read), f'the update read {sorted(set(read))}, which hold no index'

        def test_a_row_with_no_variable_reports_its_constant_built_or_read_again(self, built):
            """A build left a row with no variable out of `constant_range`, and an update of the same row reported it."""
            with (
                sps.build(NO_VARIABLE_LEFT, _no_variable_data(1.0)) as model,
                sps.build(NO_VARIABLE_LEFT, _no_variable_data(4.0)) as reference,
            ):
                built.clear()
                model.update({'floor': _no_variable_data(4.0)['floor']})
                assert not built, 'the constant changed alone, so the row was read again where it stands'
                same_build(model, reference)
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
                same_tables(model._built.tables, reference._built.tables)

    class TestWhenTheSolverIsLoadedAgain:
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
        def test_a_structure_no_rung_can_change_is_another_one(self, edited, count):
            """A type, a comparison and the sense come from the YAML; a count is compared though a table may not show it."""
            tables = _reach_tables(UPDATE_REACH)
            if count is None:
                moved = _reach_tables(override(UPDATE_REACH, [edited]))
            else:
                moved = replace(tables, **{count: getattr(tables, count) + 1})
            assert not moved.same_structure(tables), 'a model a re-solve may not be pushed onto was taken for the same'

        def test_a_pushed_update_pins_no_old_model(self, update_model):
            """The solver holds the tables it was last handed, and lets go of the ones before at the push (#1608)."""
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

            def stop_after_one(self, tables, moved):
                one = replace(moved.coefficients, **{n: v[:1] for n, v in vars(moved.coefficients).items()})
                push(self, tables, replace(moved, coefficients=one))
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

        def test_every_coefficient_changed_keeps_the_basis(self, solver_name):
            """A solver handed every coefficient at once starts from the basis it had, which stays optimal here."""
            with sps.build(DISPATCH_WITH_LOSSES, LOSSES) as model:
                model.solve(solver_name=solver_name)
                scaled = {'eff': LOSSES['eff'].with_columns(pl.col('value') * 1.01)}
                got = model.update(scaled).solve(solver_name=solver_name)
                assert SIMPLEX_ITERATIONS[solver_name](model._solver) == 0, 'the basis it had is still the optimal one'
                assert model.metrics().solver_instances == 1, 'the solver kept its load'
                with sps.build(DISPATCH_WITH_LOSSES, LOSSES | scaled) as fresh:
                    want = fresh.solve(solver_name=solver_name)
                    assert SIMPLEX_ITERATIONS[solver_name](fresh._solver) > 0, 'without it the solve has work to do'
                    assert got.objective == pytest.approx(want.objective), 'a fresh build answers alike'
                    assert got.dual('balance')['value'].to_list() == pytest.approx(
                        want.dual('balance')['value'].to_list()
                    ), 'and the prices are its prices'

        @pytest.mark.parametrize('zeros', [{3}, {0, 3, 4, 8}], ids=['one of 30', 'many of 30'])
        def test_a_coefficient_that_becomes_zero_and_back_keeps_the_solver(self, solver_name, zeros):
            """The night of a solar plant loaded the solver again and solved from nothing, in the evening and in the morning."""
            night = pl.when((pl.col('g') == 'a') & pl.col('t').is_in(zeros)).then(0.0).otherwise(pl.col('value'))
            steps = [LOSSES['eff'].with_columns(value=night), LOSSES['eff'].with_columns(pl.col('value') * 1.01)]
            iterations, from_nothing = [], []
            with sps.build(DISPATCH_WITH_LOSSES, LOSSES) as model:
                model.solve(solver_name=solver_name)
                for eff in [*steps, *steps]:
                    got = model.update({'eff': eff}).solve(solver_name=solver_name)
                    iterations.append(SIMPLEX_ITERATIONS[solver_name](model._solver))
                    with sps.build(DISPATCH_WITH_LOSSES, LOSSES | {'eff': eff}) as fresh:
                        want = fresh.solve(solver_name=solver_name)
                        assert got.objective == pytest.approx(want.objective), 'a fresh build answers alike'
                        from_nothing.append(SIMPLEX_ITERATIONS[solver_name](fresh._solver))
                assert model.metrics().solver_instances == 1, 'the solver kept its load'
            assert sum(iterations) < sum(from_nothing) / 2, 'each solve starts from the basis of the one before'

        @pytest.mark.parametrize(('zeros', 'whole'), [(100, 0), (101, 1)], ids=['one by one', 'all at once'])
        def test_highs_takes_the_model_whole_past_a_hundred_coefficients_that_become_zero(
            self, monkeypatch, zeros, whole
        ):
            """Each call that drops one moves every coefficient behind it, so many calls take longer than a load (#2515)."""
            labels, passed, taken = list(range(2000)), [], SOLVERS['highs']._pass_model
            monkeypatch.setattr(SOLVERS['highs'], '_pass_model', lambda self, *a: passed.append(1) or taken(self, *a))
            spec = named_spec('update_at_least', {'constraints': {'atleast': {'expression': 'least * x <= 1'}}})
            least = pl.DataFrame({'g': labels, 'value': np.linspace(1.0, 2.0, len(labels))})
            dark = least.with_columns(value=pl.when(pl.col('g') < zeros).then(0.0).otherwise(pl.col('value')))
            with sps.build(spec, {'g': labels, 'least': least}) as model:
                model.solve()
                for table in (dark, least):
                    passed.clear()
                    model.update({'least': table}).solve()
                    assert len(passed) == whole, 'the ways a model goes to HiGHS after its load'
                    values = table['value'].to_numpy()
                    held = np.sort(np.asarray(model._solver.handle.getLp().a_matrix_.value_))
                    assert np.array_equal(held, np.sort(values[values != 0])), 'HiGHS holds what a fresh load would'
                assert model.metrics().solver_instances == 1, 'the solver was loaded once'

        def test_a_solve_from_nothing_after_every_coefficient_changed_answers_alike(self, solver_name):
            """`start=None` forgets the last solve of a mixed-integer model whose coefficients were all handed over again."""
            spec = override(
                DISPATCH_WITH_LOSSES, [{'variables': {'p': {'domain': 'integer'}}, 'constraints': {'fuel': None}}]
            )
            doubled = {'eff': LOSSES['eff'].with_columns(pl.col('value') * 2)}
            with sps.build(spec, LOSSES) as model, sps.build(spec, LOSSES | doubled) as fresh:
                model.solve(solver_name=solver_name)
                got = model.update(doubled).solve(solver_name=solver_name, start=None)
                assert got.objective == pytest.approx(fresh.solve(solver_name=solver_name).objective), (
                    'a fresh build answers alike'
                )

        @pytest.mark.parametrize('name', ['cap', 'need', 'price', 'eff', 't'])
        def test_an_array_written_into_and_passed_again_is_seen_to_have_changed(self, solver_name, name):
            """A caller may write into a numpy array and pass it once more; the solver holds its own copy of the numbers."""
            arrays = {
                't': np.array([3, 5, 7]),
                'cap': np.array([4.0, 5.0, 6.0]),
                'price': np.array([1.0, 2.0, 3.0]),
                'eff': np.array([1.0, 0.7, 0.8]),
                'need': np.array([1.0, 2.0, 3.0]),
            }

            def source(name: str) -> Any:
                if name == 't':
                    return arrays[name]
                return pl.DataFrame({'t': pl.Series([3, 5, 7]), 'value': pl.Series(arrays[name])})

            with sps.build(ONE_OF_EACH_ROLE, {n: source(n) for n in arrays}) as model:
                model.solve(solver_name=solver_name)
                arrays[name][:] = [5, 7, 3] if name == 't' else arrays[name] * 1.5
                got = model.update({name: source(name)}).solve(solver_name=solver_name)
                with sps.build(ONE_OF_EACH_ROLE, {n: source(n) for n in arrays}) as fresh:
                    want = fresh.solve(solver_name=solver_name)
                    assert got.objective == pytest.approx(want.objective), 'a fresh build answers alike'
                    _alike_by_coordinate(got.primal('x'), want.primal('x'), values=True, where=name)

        def test_labels_written_into_and_passed_again_are_seen_to_have_changed(self):
            """A caller may write other labels into a numpy array and pass it once more; a condition on the labels reads the new ones."""
            spec = override(
                ONE_OF_EACH_ROLE, [{'constraints': {'late': {'dims': ['t'], 'where': 't > 5', 'expression': 'x >= 1'}}}]
            )
            labels = np.array([3, 5, 7])
            at = pl.Series([3, 5, 7])
            numbers = {n: pl.DataFrame({'t': at, 'value': [1.0, 2.0, 3.0]}) for n in ('cap', 'need', 'price', 'eff')}
            with sps.build(spec, numbers | {'t': labels}) as model:
                labels[:] = [7, 5, 3]
                model.update({'t': labels})
                with sps.build(spec, numbers | {'t': labels}) as fresh:
                    same_tables(model._built.tables, fresh._built.tables)

        @pytest.mark.parametrize(
            ('spec', 'data', 'name', 'table'),
            [
                pytest.param(
                    named_spec('data_parity_mapping_int'),
                    {'g': ['w', 's'], 'b': [1, 2], 'p_max': pl.DataFrame({'g': ['w', 's'], 'value': [8.0, 9.0]})},
                    'g.b',
                    lambda labels: pl.DataFrame({'g': ['w', 's'], 'b': labels}),
                    id='a-mapping',
                ),
                pytest.param(
                    named_spec('dimension_tables_two_roles'),
                    {'snapshot': [1, 2], 'cost': pl.DataFrame({'snapshot': [1, 2], 'value': [1.0, 2.0]})},
                    'cover',
                    lambda labels: pl.DataFrame({'start': labels, 'snapshot': [1, 2]}),
                    id='a-dimension-with-members',
                ),
            ],
        )
        def test_a_table_of_labels_written_into_and_passed_again_is_seen_to_have_changed(self, spec, data, name, table):
            """A caller may write other labels into a numpy array and pass its table once more (#2511)."""
            labels = np.array([1, 1])
            with sps.build(spec, data | {name: table(labels)}) as model:
                labels[:] = [1, 2]
                model.update({name: table(labels)})
                with sps.build(spec, data | {name: table(labels)}) as fresh:
                    same_tables(model._built.tables, fresh._built.tables)

        def test_a_struct_of_members_written_into_and_passed_again_is_seen_to_have_changed(self):
            """`cap` names its rows by one struct column over arrays the caller writes into (#2507)."""
            capped = {'parameters': {'cap': {'dims': ['cover']}}, 'variables': {'x': {'bounds': {'upper': 'cap'}}}}
            spec, start = named_spec('update_members_over_an_alias', capped), np.array([0, 1])

            def cap(*values: float) -> dict[str, object]:
                members = pl.DataFrame({'start': start, 'plant': ['a', 'a']}).to_struct('cover')
                return {'cap': pl.DataFrame({'cover': members, 'value': values})}

            cover = pl.DataFrame({'start': [0, 1], 'plant': ['a', 'a']})
            data = {'snapshot': [0, 1], 'plant': ['a'], 'cover': cover}
            with sps.build(spec, data | cap(5.0, 10.0)) as model:
                start[:] = [1, 0]
                change = cap(6.0, 11.0)
                with sps.build(spec, data | change) as fresh:
                    same_tables(model.update(change)._built.tables, fresh._built.tables)

        def test_solving_the_same_model_twice_keeps_the_solver(self, update_model):
            """A second solve of an *unchanged* model takes the loaded solver (#1608)."""
            update_model.solve()
            update_model.solve()
            assert update_model.metrics().solver_instances == 1, 'keeping it means not loading it twice'

        def test_a_model_loaded_again_pins_none_of_the_old_one(self, update_model):
            """The solver an update closes lets go of the tables it had before the new one loads (#1608)."""
            update_model.solve()
            released = weakref.ref(update_model._built.tables.rows)
            closed = update_model._solver
            update_model.update({'snapshot': UPDATE_SNAPSHOTS[::-1]}).solve(solver_options={'threads': 1})
            gc.collect()
            assert closed.handle is None, 'other options load again'
            assert released() is None, (
                "the rebuilt-over model's rows are still reachable, so the closed solver kept them"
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

        @pytest.mark.parametrize(
            'changed',
            [
                pytest.param({'eff': [0.5, 4.0]}, id='a coefficient of its linear part'),
                pytest.param({'eff': [0.0, 1.0]}, id='a coefficient of its linear part that becomes zero'),
                pytest.param({'demand': [12.0]}, id='its constant'),
            ],
        )
        def test_a_quadratic_constraint_with_a_new_number_loads_again(self, changed):
            """A quadratic row goes to the solver whole, so a new number in it loads the model again."""
            pytest.importorskip('gurobipy', reason='only the gurobi sink takes a quadratic constraint')
            spec = override(
                UPDATE_ROLES,
                [{'constraints': {'meet': {'expression': 'sum(eff * p + p * p, over=generator) >= demand'}}}],
            )
            new = _roles(**changed)
            with sps.build(spec, UPDATE_ROLE_DATA) as model, sps.build(spec, UPDATE_ROLE_DATA | new) as reference:
                model.solve(solver_name='gurobi')
                got = model.update(new).solve(solver_name='gurobi').objective
                assert got == pytest.approx(reference.solve(solver_name='gurobi').objective, rel=1e-6), (
                    'a fresh build answers alike'
                )
                assert model.metrics().solver_instances == 2, 'a quadratic row with a new number was kept'

    class TestWhatAnUpdateReadsAgain:
        def test_an_update_of_a_constant_leaves_the_coefficients_alone(self, update_model):
            """A parameter that scales no variable changes no coefficient, so the matrix is the one the last build made."""
            before = update_model._built.tables.matrix
            update_model.update(
                {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [41.0, 81.0, 56.0, 96.0]})}
            )
            assert update_model._built.tables.matrix is before, 'nothing wrote a coefficient'
