"""Re-solving one built model with new numbers: an update answers what a fresh build answers, on a kept solver or not.

`metrics().solver_instances` says which; the one case that is a build alone is in ``tests/test_update.py``.
"""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

import polars as pl
import pytest
from mathspec import override, to_spec
from polars.testing import assert_frame_equal

import specsolve as sps
from specsolve import _api, _encoding, _sources
from specsolve._engine import assembly, linear_update
from specsolve._names import InternalColumn
from specsolve._sinks import SOLVERS
from tests.helpers import named_spec, port_sources
from tests.models import (
    DISPATCH_YAML,
    KNAPSACK,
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


#: `COEFFICIENT` in `meet`, so each parameter of `UPDATE_ROLES` but `on` moves a number of its own kind.
UPDATE_EVERY_ROLE = named_spec(
    'update_roles', {'constraints': {'meet': {'expression': 'sum(eff * p, over=generator) >= demand'}}}
)

MANY_GENERATORS = [f'g{i:03}' for i in range(500)]


def _many_roles(eff: list[float], cap: float, price: float) -> dict[str, pl.DataFrame]:
    """`eff` as given for the 500 of [`MANY_GENERATORS`], one `cap` for all, and a `price` that rises by one from each to the next."""
    values = {'eff': eff, 'cap': [cap] * 500, 'price': [price + i for i in range(500)]}
    return {name: pl.DataFrame({'generator': MANY_GENERATORS, 'value': column}) for name, column in values.items()}


MANY_ROLE_DATA = {'generator': MANY_GENERATORS, 'demand': 90.5} | _many_roles([1.0] * 500, 1.0, 1.0)
MANY_ROLE_DATA['on'] = MANY_ROLE_DATA['eff']

KINDS = named_spec('at_kinds')


def _kinds(limit: list[float], **mapped: str) -> dict[str, Any]:
    """Units a, b and c, each of the kind *mapped* gives it, and a limit for the kinds main and spare."""
    return {
        'f': ['a', 'b', 'c'],
        'kind': ['main', 'spare'],
        'f.kind': pl.DataFrame({'f': list(mapped), 'kind': list(mapped.values())}),
        'limit': pl.DataFrame({'kind': ['main', 'spare'], 'value': limit}),
    }


@pytest.fixture
def linear(monkeypatch) -> list[bool]:
    """One entry per update that was linear, and so put new numbers on the standing build rather than building again."""
    real = linear_update.LinearUpdate.put_on
    took: list[bool] = []
    monkeypatch.setattr(linear_update.LinearUpdate, 'put_on', lambda *args: took.append(True) or real(*args))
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
    alike = None if want.objective_range is None else pytest.approx(want.objective_range, rel=1e-12)
    assert got.objective_range == alike, f'{where}: another objective range'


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
    """The first line where the files *got* and *expected* write part, or ``None`` where they write the same model.

    A number may differ in its last bits: a linear update multiplies a
    parameter's value by a factor it worked out once, where a build multiplies the
    factors in the order the expression wrote them.
    """
    got.write(path / 'got.lp')
    expected.write(path / 'expected.lp')
    lines = [(path / name).read_text().splitlines() for name in ('got.lp', 'expected.lp')]
    for number, (a, b) in enumerate(zip(*lines, strict=False), start=1):
        if a != b and not _alike_to_the_last_bits(a, b):
            return f'line {number}: {a!r}, a fresh build writes {b!r}'
    return None if len(lines[0]) == len(lines[1]) else f'{len(lines[0])} lines, a fresh build writes {len(lines[1])}'


def _alike_to_the_last_bits(a: str, b: str) -> bool:
    """Whether two lines hold the same words, each number within 1e-12 of the other's."""
    words = a.split(), b.split()
    if len(words[0]) != len(words[1]):
        return False
    for ours, theirs in zip(*words, strict=True):
        try:
            if float(ours) != pytest.approx(float(theirs), rel=1e-12, abs=0.0):
                return False
        except ValueError:
            if ours != theirs:
                return False
    return True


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
                assert model.metrics().solver_instances == 1, 'rows added to the ones loaded go onto the loaded solver'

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
                    1,
                    id='a coefficient to zero before another constraint',
                ),
                pytest.param(
                    {'constraints': {'meet': {'expression': 'sum(p / eff, over=generator) >= demand'}}},
                    {'eff': [0.5, 2.0]},
                    False,
                    1,
                    id='a divisor',
                ),
                pytest.param(
                    {'constraints': {'meet': {'expression': 'sum(p * eff ** 2, over=generator) >= demand'}}},
                    {'eff': [0.5, 2.0]},
                    False,
                    1,
                    id='a power',
                ),
                pytest.param(
                    {'constraints': {'meet': {'expression': 'sum(eff * cap * p, over=generator) >= demand'}}},
                    {'eff': [0.5, 2.0], 'cap': [8.0, 9.0]},
                    False,
                    1,
                    id='two parameters multiplied together',
                ),
                pytest.param(
                    {'constraints': {'meet': {'expression': 'sum(eff * cap * p, over=generator) >= demand'}}},
                    {'eff': [0.5, 2.0]},
                    True,
                    1,
                    id='one of two parameters multiplied together',
                ),
                pytest.param(
                    {'constraints': {'meet': {'expression': 'sum(p, over=generator) >= demand * sum(eff)'}}},
                    {'demand': [5.0], 'eff': [0.5, 2.0]},
                    False,
                    1,
                    id='two parameters multiplied together in a constant',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(eff * p * p)'}},
                    {'eff': [0.5, 2.0]},
                    False,
                    1,
                    id='the coefficient of a squared variable',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(p * price) + sum(eff * cap)'}},
                    {'eff': [0.5, 2.0]},
                    True,
                    1,
                    id='the objective constant',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(p * price) + sum(eff * cap)'}},
                    {'eff': [0.5, 2.0], 'cap': [8.0, 9.0]},
                    True,
                    1,
                    id='two parameters multiplied together in the objective constant',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(p * price) + sum((p - eff) * (p - eff))'}},
                    {'eff': [0.5, 2.0], 'price': [3.0, 1.0]},
                    True,
                    1,
                    id='a parameter squared in the objective constant, and a cost beside it',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(p * price) + sum(eff ** 2)'}},
                    {'eff': [0.5, 2.0]},
                    False,
                    1,
                    id='a power in the objective constant',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(eff * price * p)'}},
                    {'eff': [0.5, 2.0], 'price': [3.0, 1.0]},
                    False,
                    1,
                    id='two parameters multiplied together in a cost',
                ),
                pytest.param(
                    {'variables': {'p': {'domain': 'integer'}}},
                    {'cap': [8.4, 9.9999999]},
                    True,
                    1,
                    id='a bound of whole values',
                ),
                pytest.param(
                    {}, {'cap': [9.0, 8.0], 'price': [3.0, 1.0], 'demand': [5.0]}, True, 1, id='three at once'
                ),
                pytest.param(
                    {'variables': {'p': {'bounds': {'upper': 'demand'}}}},
                    {'demand': [5.0]},
                    True,
                    1,
                    id='one value that bounds every column and is a constant too',
                ),
                pytest.param(
                    {
                        'variables': {'p': {'where': 'on > 1'}, 'q': {'dims': ['generator'], 'where': 'on > 0'}},
                        'constraints': {
                            'meet': {'expression': 'sum(q, over=generator) >= demand'},
                            'each': {'dims': ['generator'], 'where': 'on > 0', 'expression': 'q <= cap'},
                        },
                        'objective': {'expression': 'sum(p * price) + sum(q * price)'},
                    },
                    {'cap': [8.0, 9.0], 'price': [3.0, 1.0]},
                    True,
                    1,
                    id='a variable with no column',
                ),
                pytest.param(
                    {'variables': {'p': {'where': 'on > 0'}}}, {'on': [0.0, 1.0]}, False, 2, id='a variable where'
                ),
                pytest.param(
                    {'constraints': {'meet': {'where': 'demand > 10'}}},
                    {'demand': [15.0]},
                    False,
                    1,
                    id='a constraint where',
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
        def test_new_numbers_are_put_on_the_standing_build_only_where_nothing_else_can_change(
            self, linear, entries, change, skips, loads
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
                _same_diagnostics(model, reference, 'the numbers an update gave')
                assert model.solve().objective == pytest.approx(reference.solve().objective), (
                    'a fresh build answers alike'
                )
                assert bool(linear) is skips, f'the update {"skipped" if linear else "ran"} the build'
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
        def test_a_parameter_that_picks_which_coefficients_exist_is_built_again(self, linear, spec, data, change):
            """A `cases:` condition over variables, or a shift's named offset, decides which coefficients exist without scaling a variable."""
            with sps.build(spec, data) as model, sps.build(spec, data | change) as reference:
                model.update(change)
                _same_tables(model._built.tables, reference._built.tables)
            assert not linear, 'a parameter that decides which coefficients exist was read again on the old indices'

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
                    set(),
                    id='new numbers at the rows a parameter had',
                ),
                pytest.param(
                    {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS[::-1], 'value': [41.0, 81.0, 56.0, 96.0]})},
                    set(),
                    id='a parameter with its rows in another order',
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
            """A parameter whose own source and whose dimensions' labels an update leaves alone is neither shaped nor checked again, nor is one given new numbers at the rows it had."""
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
            """Each numeric parameter moved in turn on one model, then all put back in one update: a fresh build's LP file, each number to its last bits."""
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

        def test_an_update_that_breaks_an_assumption_is_refused(self, linear):
            """`cap` moves a bound alone, and the assumption that reads it is still checked on every update."""
            spec = override(UPDATE_ROLES, [{'assumptions': {'sized': {'holds': 'cap > 0'}}}])
            with (
                sps.build(spec, UPDATE_ROLE_DATA) as model,
                pytest.raises(sps.errors.DataError, match="assumption 'sized' does not hold"),
            ):
                model.update(_roles(cap=[-3.0, 4.0]))
            assert not linear, 'numbers an assumption reads were put on the standing build unchecked'

        def test_a_column_of_another_length_is_refused_as_a_build_refuses_it(self, linear):
            """A column is positional, so one value more than the labels is refused, however the last column was read."""
            with (
                sps.build(UPDATE_ROLES, UPDATE_ROLE_DATA | {'cap': pl.Series([10.0, 10.0])}) as model,
                pytest.raises(sps.errors.DataError, match="3 values against 2 'generator' labels"),
            ):
                model.update({'cap': pl.Series([9.0, 8.0, 7.0])})
            assert not linear, 'a column of another length was put on the standing build'

        def test_numbers_whose_product_is_past_a_float_are_refused_as_a_build_refuses_them(self, linear):
            """`eff * on` at 1e200 each is not finite, which a build refuses where it reads the coefficient."""
            spec = override(
                UPDATE_ROLES, [{'constraints': {'meet': {'expression': 'sum(eff * on * p, over=generator) >= demand'}}}]
            )
            with (
                sps.build(spec, UPDATE_ROLE_DATA | _roles(on=[1e200, 1.0])) as model,
                pytest.raises(sps.errors.DataError, match=r"constraint 'meet': 1 value\(s\) are not finite"),
            ):
                model.update(_roles(eff=[1e200, 1.0]))
            assert not linear, 'a coefficient that is not finite was put on the standing build'

        def test_an_update_of_numbers_alone_leaves_no_solve_to_explain(self):
            """The solver no longer holds the model its last solve answered, so there is no infeasible subsystem to ask for."""
            with sps.build(UPDATE_ROLES, UPDATE_ROLE_DATA | _roles(demand=[50.0])) as model:
                assert model.solve().termination_condition == 'infeasible'
                model.update(_roles(demand=[51.0]))
                with pytest.raises(sps.errors.SpecsolveError, match='there is no solve to explain'):
                    model.infeasible_subsystem()

        @pytest.mark.parametrize(
            ('value', 'refusal'),
            [
                pytest.param(None, 'with no value', id='no value'),
                pytest.param(float('nan'), 'with no value', id='not a number'),
                pytest.param(float('inf'), 'infinite value', id='an infinite value'),
            ],
        )
        def test_a_value_a_build_refuses_is_refused_at_the_rows_a_parameter_had(self, linear, value, refusal):
            """A table that differs from the last in its numbers alone still has to give what a parameter's values may be."""
            with (
                sps.build(UPDATE_ROLES, UPDATE_ROLE_DATA) as model,
                pytest.raises(sps.errors.DataError, match=refusal),
            ):
                model.update(_roles(cap=[value, 4.0]))
            assert not linear, 'a value a build refuses was put on the standing build'


class TestEdgeCases:
    class TestAnUpdateAnswersWhatAFreshBuildAnswers:
        @pytest.mark.parametrize(
            'steps',
            [
                pytest.param([{'cap': [9.0, 8.0]}, {'cap': [4.0, 6.0]}, None], id='one parameter twice before a solve'),
                pytest.param(
                    [{'cap': [4.0, 6.0]}, {'price': [3.0, 1.0]}, None], id='another parameter before the first was sent'
                ),
                pytest.param(
                    [{'cap': [4.0, 6.0], 'price': [3.0, 1.0]}, None, {'cap': [9.0, 8.0]}, None],
                    id='some of the parameters the last update gave',
                ),
                pytest.param(
                    [
                        {'cap': [4.0, 6.0]},
                        None,
                        {'price': [3.0, 1.0]},
                        None,
                        {'cap': [9.0, 8.0]},
                        None,
                        {'price': [1.0, 2.0]},
                        None,
                    ],
                    id='two parameters in turn',
                ),
                pytest.param(
                    [{'eff': [0.0, 2.0]}, None, {'eff': [0.5, 2.0]}, None, {'eff': [1.0, 0.0]}, None],
                    id='a coefficient to zero and back',
                ),
                pytest.param(
                    [{'eff': [0.0, 2.0]}, {'demand': [5.0]}, None, {'eff': [0.5, 2.0]}, {'cap': [4.0, 6.0]}, None],
                    id='a coefficient unsent when another parameter moves',
                ),
                pytest.param(
                    [{'demand': [5.0]}, None, {'generator': UPDATE_ROLE_GENERATORS}, None, {'cap': [4.0, 6.0]}, None],
                    id='a build between two solves',
                ),
                pytest.param(
                    [{'demand': [5.0]}, None, {'demand': [8.0]}, None, {'demand': [5.0]}, None],
                    id='a number back where the solver last had it',
                ),
            ],
        )
        def test_a_run_of_updates_reaches_the_loaded_solver_as_a_fresh_build_of_each_would(self, steps, solver_name):
            """What the solver is sent is the difference from what it was last sent, whatever was updated between two solves."""
            data = dict(UPDATE_ROLE_DATA)
            with sps.build(UPDATE_EVERY_ROLE, data) as model:
                model.solve(solver_name=solver_name)
                for step in steps:
                    if step is not None:
                        change = {name: value for name, value in step.items() if name == 'generator'}
                        change |= _roles(**{name: value for name, value in step.items() if name not in change})
                        model.update(change)
                        data |= change
                        continue
                    got = model.solve(solver_name=solver_name)
                    with sps.solve(UPDATE_EVERY_ROLE, data, solver_name=solver_name) as fresh:
                        assert got.objective == pytest.approx(fresh.objective, rel=1e-9), f'after {step}'
                        assert_frame_equal(got.primal('p'), fresh.primal('p'), rel_tol=1e-9, abs_tol=1e-9)
                assert model.metrics().solver_instances == 1, 'every update went onto the loaded solver'

        def test_a_build_then_an_update_of_numbers_before_one_solve_reaches_the_solver_whole(self, solver_name):
            """The build moved a column, which the linear update after it does not list, so the solver is compared with the build whole."""
            spec = override(UPDATE_ROLES, [{'variables': {'p': {'where': 'on > 0'}}}])
            data = UPDATE_ROLE_DATA | _roles(demand=[5.0])
            with sps.build(spec, data) as model:
                model.solve(solver_name=solver_name)
                model.update(_roles(on=[0.0, 1.0]))
                model.update(_roles(cap=[4.0, 6.0]))
                got = model.solve(solver_name=solver_name)
                after = data | _roles(on=[0.0, 1.0], cap=[4.0, 6.0])
                with sps.solve(spec, after, solver_name=solver_name) as fresh:
                    assert got.objective == pytest.approx(fresh.objective, rel=1e-9), 'the optimum of a fresh build'
                assert model.metrics().solver_instances == 2, 'a build that moved a column loads the solver again'

        def test_a_build_after_coefficients_were_sent_by_index_loads_the_solver_again(self, solver_name):
            """A solver sent coefficients one at a time cannot say which of a build's differ from its own, so the build is loaded."""
            back = {'generator': UPDATE_ROLE_GENERATORS} | _roles(eff=[1.0, 1.0])
            with sps.build(UPDATE_EVERY_ROLE, UPDATE_ROLE_DATA) as model:
                model.solve(solver_name=solver_name)
                model.update(_roles(eff=[2.0, 1.0])).solve(solver_name=solver_name)
                got = model.update(back).solve(solver_name=solver_name)
                with sps.solve(UPDATE_EVERY_ROLE, UPDATE_ROLE_DATA | back, solver_name=solver_name) as fresh:
                    assert got.objective == pytest.approx(fresh.objective, rel=1e-9), 'the optimum of a fresh build'
                assert model.metrics().solver_instances == 2, 'the build after the coefficients went by index is loaded'

        def test_other_options_after_an_update_of_numbers_alone_load_the_model_again(self, update_model):
            """Options are recorded at the load, so numbers that could be pushed still go to a solver told the same ones."""
            update_model.solve(solver_options={'time_limit': 60.0})
            update_model.update(_load(10.0, 20.0, 30.0, 40.0)).solve(solver_options={'time_limit': 60.0})
            assert update_model.metrics().solver_instances == 1, 'the same options keep the solver'
            update_model.update(_load(11.0, 21.0, 31.0, 41.0)).solve(solver_options={'time_limit': 120.0})
            assert update_model.metrics().solver_instances == 2, 'a solver told the first options cannot be told others'

        def test_an_update_of_numbers_alone_sends_the_solver_only_the_numbers_that_moved(self, monkeypatch):
            """One generator's bound and the one constant moved, so the solver is sent that column and that row and nothing else."""
            member = SOLVERS['highs']
            push, sent = member._push, []
            monkeypatch.setattr(
                member, '_push', lambda self, tables, moved: sent.append(moved) or push(self, tables, moved)
            )
            with sps.build(UPDATE_EVERY_ROLE, UPDATE_ROLE_DATA) as model:
                model.solve()
                model.update(_roles(cap=[10.0, 10.0], demand=[8.0], price=[1.0, 2.0], eff=[1.0, 1.0])).solve()
                model.update(_roles(cap=[10.0, 7.0], demand=[5.0], price=[1.0, 2.0], eff=[1.0, 1.0])).solve()
                model.solve()
            assert len(sent) == 3, 'one push per solve after the load'
            whole, moved, again = sent
            listed = [len(whole.bounded), len(whole.priced), len(whole.rows), len(whole.coefficients)]
            assert listed == [2, 2, 1, 2], (
                'the first push after a parameter is first updated sends every number it moves'
            )
            assert (moved.bounded.tolist(), moved.upper.tolist()) == ([1], [7.0]), 'the one bound that moved'
            assert (moved.rows.tolist(), moved.constant.tolist()) == ([0], [5.0]), 'the one constant that moved'
            assert (len(moved.priced), len(moved.coefficients)) == (0, 0), 'a cost and a coefficient given as they were'
            assert not moved.quadratic_objective, 'no quadratic objective was sent again'
            nothing = [len(again.bounded), len(again.priced), len(again.rows), len(again.coefficients)]
            assert nothing == [0, 0, 0, 0], 'a solve with no update between sends nothing'

        @pytest.mark.parametrize(
            ('before', 'after', 'one_by_one'),
            [
                pytest.param([0.0] * 1 + [2.0] * 499, [0.0] * 21 + [2.0] * 479, 20, id='a few leave'),
                pytest.param([0.0] * 21 + [2.0] * 479, [0.0] * 1 + [2.0] * 499, 20, id='a few enter'),
                pytest.param([0.0] * 1 + [2.0] * 499, [0.0] * 401 + [2.0] * 99, 0, id='many leave'),
                pytest.param([0.0] * 401 + [2.0] * 99, [0.0] * 1 + [2.0] * 499, 0, id='many enter'),
                pytest.param([2.0] * 500, [3.0] * 500, 500, id='many change and none crosses zero'),
                pytest.param(None, [0.0] * 401 + [2.0] * 99, 0, id='many leave at the first update'),
            ],
        )
        def test_highs_takes_the_model_whole_where_many_coefficients_reach_or_leave_zero(
            self, monkeypatch, before, after, one_by_one
        ):
            """HiGHS moves its matrix along for each coefficient that enters or leaves it, so 25,000 took 2 s (#2515)."""
            import highspy

            change, changed = highspy.Highs.changeCoeff, []
            monkeypatch.setattr(
                highspy.Highs, 'changeCoeff', lambda self, *entry: changed.append(entry) or change(self, *entry)
            )

            with (
                sps.build(UPDATE_EVERY_ROLE, MANY_ROLE_DATA) as model,
                sps.build(UPDATE_EVERY_ROLE, MANY_ROLE_DATA | _many_roles(after, 2.0, 5.0)) as fresh,
            ):
                model.solve()
                if before is not None:
                    model.update(_many_roles(before, 1.5, 3.0)).solve()
                handle = model._solver.handle
                basis = handle.getBasis().col_status
                changed.clear()
                model.update(_many_roles(after, 2.0, 5.0))._handoff('highs', None)
                assert len(changed) == one_by_one, 'how many coefficients HiGHS was sent one at a time'
                assert handle.getBasis().col_status == basis, 'the next solve starts from where the last one ended'
                assert model.solve().objective == pytest.approx(fresh.solve().objective), 'a fresh build answers alike'
                assert model._solver.handle is handle, 'the solver stayed loaded'

        @pytest.mark.parametrize(
            ('patch', 'has_basis'),
            [
                pytest.param({'objective': {'expression': 'sum(p * price + p * p)'}}, True, id='a quadratic objective'),
                pytest.param(
                    {'variables': {'p': {'domain': 'integer'}}}, False, id='whole values, which leave no basis'
                ),
            ],
        )
        def test_highs_passed_the_model_whole_holds_what_a_fresh_build_does_and_the_basis_it_had(
            self, patch, has_basis
        ):
            """A basis put back where the solve left none is one nobody solved for, and it turns presolve off (#2515)."""
            spec = override(UPDATE_EVERY_ROLE, [patch])
            many = _many_roles([0.0] * 401 + [2.0] * 99, 2.0, 5.0)
            with sps.build(spec, MANY_ROLE_DATA) as model, sps.build(spec, MANY_ROLE_DATA | many) as fresh:
                model.solve()
                model.update(many)._handoff('highs', None)
                assert model._solver.handle.getBasis().valid == has_basis, 'a basis only where the last solve left one'
                assert model.solve().objective == pytest.approx(fresh.solve().objective), 'a fresh build answers alike'

        def test_a_solve_asking_for_other_options_loads_the_model_again(self, update_model):
            """Options are recorded at the load, so they are part of what may be kept."""
            update_model.solve(solver_options={'time_limit': 60.0})
            update_model.solve(solver_options={'time_limit': 120.0})
            assert update_model.metrics().solver_instances == 2, 'a solver told the first options cannot be told others'
            update_model.solve(solver_options={'time_limit': 120.0})
            assert update_model.metrics().solver_instances == 2, 'the same options ask for the model the solver holds'

        def test_a_solve_naming_another_solver_loads_that_solver(self, update_model):
            """A loaded solver is kept only for a solve that names it."""
            pytest.importorskip('gurobipy', reason='the second solver here is gurobi')
            first = update_model.solve().objective
            second = update_model.solve(solver_name='gurobi').objective
            assert update_model._solver.name == 'gurobi', 'the solver of the first solve answered the second'
            assert second == pytest.approx(first), 'the optimum either solver reaches'
            assert update_model.metrics().solver_instances == 2, 'the second solver was loaded'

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
            """An update that builds, stopped after its `load` joined the sources, leaves no build to keep from, so the next reads it."""
            load = _load(10.0, 20.0, 30.0, 40.0)
            cost = {'cost': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [1.0, 2.0, 60.0]})}
            choose = _api._unchanged

            def interrupted(*args):
                monkeypatch.setattr(_api, '_unchanged', choose)
                raise KeyboardInterrupt

            monkeypatch.setattr(_api, '_unchanged', interrupted)
            with pytest.raises(KeyboardInterrupt):
                update_model.update(load | {'snapshot': UPDATE_SNAPSHOTS})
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
        def test_a_linear_update_reports_what_a_build_does(self, linear, spec, before, after, constant_range):
            """A row with no variable is in `constant_range`, and an entry that holds nothing has no number to move."""
            with sps.build(spec, before) as model, sps.build(spec, before | after) as reference:
                model.update(after)
                assert linear, 'the numbers changed alone, so the update put them on the standing build'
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
            ],
        )
        def test_a_change_that_decides_which_coefficients_exist_builds_in_full(self, linear, spec, data, change):
            with sps.build(spec, data) as model, sps.build(spec, data | change) as reference:
                model.update(change)
                _same_tables(model._built.tables, reference._built.tables)
            assert not linear, 'a parameter that decides which coefficients exist was read again on the old indices'

        def test_a_number_feeding_a_constraint_an_absence_left_a_row_out_of_moves_the_rows_built(self, linear):
            """`lim` has no row at `b`, so `each` builds at `a` alone, and a new `cap` moves that one constant."""
            spec = override(
                UPDATE_ROLES,
                [
                    {
                        'parameters': {'lim': {'dims': ['generator'], 'missing': 'absent'}},
                        'constraints': {'each': {'dims': ['generator'], 'expression': 'p * lim <= cap'}},
                    }
                ],
            )
            data = UPDATE_ROLE_DATA | {'lim': pl.DataFrame({'generator': ['a'], 'value': [1.0]})}
            change = _roles(cap=[8.0, 9.0])
            with sps.build(spec, data) as model, sps.build(spec, data | change) as reference:
                model.update(change)
                _same_tables(model._built.tables, reference._built.tables)
                _same_diagnostics(model, reference, 'a row an absence left out')
            assert linear, 'the numbers changed alone, so the update put them on the standing build'

        def test_a_coefficient_of_a_quadratic_constraint_builds_in_full_and_loads_again(self, linear):
            """A quadratic row goes to a sink whole, coefficients and all, so no update of one is linear and none is pushed."""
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
            assert not linear, 'an update of a coefficient of a quadratic row was linear'

        def test_a_plan_reads_nothing_for_an_entry_without_an_index(self, monkeypatch):
            """A variable or constraint that holds nothing has no number to move, so a linear update queries none of it."""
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

        def test_a_row_with_no_variable_reports_its_constant_built_or_updated(self, linear):
            """A row with no variable is in `constant_range`, whether a build or a linear update gave its constant."""
            with (
                sps.build(NO_VARIABLE_LEFT, _no_variable_data(1.0)) as model,
                sps.build(NO_VARIABLE_LEFT, _no_variable_data(4.0)) as reference,
            ):
                model.update({'floor': _no_variable_data(4.0)['floor']})
                assert linear, 'the constant changed alone, so the update put it on the standing build'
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

        @pytest.mark.parametrize(
            ('entries', 'data', 'change'),
            [
                pytest.param({}, {}, {}, id='nothing'),
                pytest.param(
                    {'parameters': {'price': {'missing': 'absent'}}},
                    {'price': pl.DataFrame({'generator': ['a'], 'value': [1.0]})},
                    {'price': pl.DataFrame({'generator': ['a'], 'value': [3.0]})},
                    id='a parameter with a row left out',
                ),
                pytest.param(
                    {'parameters': {'price': {'missing': 0}}},
                    {'price': pl.DataFrame({'generator': ['a'], 'value': [1.0]})},
                    {'price': pl.DataFrame({'generator': ['a'], 'value': [3.0]})},
                    id='a parameter with a row filled',
                ),
                pytest.param(
                    {'assumptions': {'sized': {'holds': 'cap > 0'}}},
                    {},
                    _roles(cap=[9.0, 8.0]),
                    id='a parameter an assumption reads',
                ),
                pytest.param(
                    {'variables': {'p': {'where': 'on > 0'}}}, {}, _roles(on=[0.0, 1.0]), id='a parameter a where reads'
                ),
                pytest.param(
                    {'parameters': {'on': {'dtype': 'bool'}}},
                    {'on': pl.DataFrame({'generator': UPDATE_ROLE_GENERATORS, 'value': [True, True]})},
                    {'on': pl.DataFrame({'generator': UPDATE_ROLE_GENERATORS, 'value': [False, True]})},
                    id='a parameter that holds no number',
                ),
            ],
        )
        def test_an_update_that_is_not_linear_builds_in_full(self, linear, entries, data, change):
            """A linear update gives numbers at the rows a dense table had; anything else is read and built as a first build is."""
            spec, data = override(UPDATE_ROLES, [entries]), UPDATE_ROLE_DATA | data
            with sps.build(spec, data) as model, sps.build(spec, data | change) as reference:
                model.update(change)
                _same_tables(model._built.tables, reference._built.tables)
            assert not linear, 'an update that is not linear was put on the standing build'

        @pytest.mark.parametrize(
            ('data', 'change'),
            [
                pytest.param({'demand': 8.0}, {'demand': 5.0}, id='a number'),
                pytest.param({'cap': pl.Series([10.0, 10.0])}, {'cap': pl.Series([9.0, 8.0])}, id='a column'),
                pytest.param({'cap': [10.0, 10.0]}, {'cap': [9.0, 8.0]}, id='a list'),
                pytest.param({}, {'cap': _roles(cap=[9.0, 8.0])['cap'].lazy()}, id='a query'),
                pytest.param({}, {'cap': {'a': 9.0, 'b': 8.0}}, id='a mapping from labels'),
                pytest.param(
                    {},
                    {
                        'cap': pl.DataFrame(
                            {'generator': UPDATE_ROLE_GENERATORS, 'note': ['x', 'y'], 'value': [9.0, 8.0]}
                        )
                    },
                    id='a table with a column more',
                ),
                pytest.param(
                    {'cap': _roles(cap=[10.0, 10.0])['cap'].lazy()},
                    {'cap': pl.DataFrame({'generator': UPDATE_ROLE_GENERATORS, 'value': [9.0, 8.0]})},
                    id='a table after a query',
                ),
                pytest.param(
                    {'cap': pl.DataFrame({'generator': ['b', 'a'], 'value': [10.0, 7.0]})},
                    {'cap': pl.DataFrame({'generator': ['b', 'a'], 'value': [8.0, 9.0]})},
                    id='a table whose rows are not in label order',
                ),
                pytest.param(
                    {'price': pl.DataFrame({'generator': ['b', 'a'], 'value': [2.0, 1.0]})},
                    {'price': pl.DataFrame({'generator': ['b', 'a'], 'value': [5.0, 3.0]})},
                    id='a cost whose rows are not in label order',
                ),
                pytest.param(
                    {'eff': pl.DataFrame({'generator': ['b', 'a'], 'value': [1.0, 1.0]})},
                    {'eff': pl.DataFrame({'generator': ['b', 'a'], 'value': [2.0, 0.5]})},
                    id='a coefficient whose rows are not in label order',
                ),
                pytest.param(
                    {},
                    {'cap': pl.DataFrame({'generator': ['b', 'a'], 'value': [8.0, 9.0]})},
                    id='rows in another order',
                ),
                pytest.param(
                    {'cap': _roles(cap=[10.0, 10.0])['cap'].lazy()},
                    {'cap': pl.DataFrame({'generator': ['b', 'a'], 'value': [8.0, 9.0]})},
                    id='rows in another order after a query',
                ),
                pytest.param(
                    {},
                    {'cap': pl.DataFrame({'generator': UPDATE_ROLE_GENERATORS, 'value': [9, 8]})},
                    id='whole numbers where the table gave floats',
                ),
                pytest.param({'demand': 8}, {'demand': 5.5}, id='a float where the number was whole'),
                pytest.param({'demand': 8.0}, {'demand': 5}, id='a whole number where it was a float'),
                pytest.param(
                    {'cap': pl.Series([10, 10])},
                    {'cap': pl.Series([9.5, 8.5])},
                    id='floats where the column gave whole numbers',
                ),
            ],
        )
        def test_each_source_that_gives_numbers_at_the_rows_it_had_is_put_on_the_standing_build(
            self, linear, data, change
        ):
            """A number, a column and a table are compared with the source before them, and any other source is read and compared with the rows built from."""
            data = UPDATE_ROLE_DATA | data
            with (
                sps.build(UPDATE_EVERY_ROLE, data) as model,
                sps.build(UPDATE_EVERY_ROLE, data | change) as reference,
            ):
                model.update(change)
                _same_tables(model._built.tables, reference._built.tables)
                for name, table in reference._built.attached.parameters.items():
                    got = model._built.attached.parameters[name].collect()
                    assert_frame_equal(got, table.collect(), check_row_order=False)
                _same_diagnostics(model, reference, 'numbers at the rows they had')
                assert model.solve().objective == pytest.approx(reference.solve().objective, rel=1e-12), (
                    'the optimum of a fresh build, to rounding'
                )
            assert linear, 'the numbers changed alone, so the update put them on the standing build'

        @pytest.mark.parametrize(
            ('entries', 'data', 'upper'),
            [
                pytest.param({}, _kinds([4.0, 1.0], a='main', b='spare', c='main'), [6.0, 3.0, 6.0], id='every unit'),
                pytest.param(
                    {
                        'mappings': {'f': {'kind': {'missing': 'absent'}}},
                        'variables': {'x': {'bounds': {'upper': 'at(limit, by=f[kind], missing=2)'}}},
                    },
                    _kinds([4.0, 1.0], a='main', c='spare'),
                    [6.0, 2.0, 3.0],
                    id='a unit of no kind keeps the bound its lookup writes',
                ),
            ],
        )
        def test_a_bound_looked_up_through_a_mapping_follows_the_value_it_reads(self, linear, entries, data, upper):
            """`x`'s upper bound is the limit of its unit's kind, so a new limit moves the bound of each unit of that kind."""
            spec = override(KINDS, [entries])
            change = {'limit': data['limit'].with_columns(value=pl.Series([6.0, 3.0]))}
            with sps.build(spec, data) as model, sps.build(spec, data | change) as reference:
                model.update(change)
                _same_tables(model._built.tables, reference._built.tables)
                assert model._built.tables.cols.get_column(InternalColumn.UB).to_list() == upper, (
                    'each unit bounded by the new limit of its kind'
                )
            assert linear, 'the numbers changed alone, so the update put them on the standing build'

        @pytest.mark.parametrize(
            ('spec', 'data', 'change'),
            [
                pytest.param(
                    override(
                        KINDS,
                        [
                            {
                                'mappings': {'f': {'kind': {'missing': 'absent'}}},
                                'variables': {'x': {'bounds': {'upper': 10}}},
                                'constraints': {'c': {'expression': 'x <= at(limit, by=f[kind], missing=2)'}},
                            }
                        ],
                    ),
                    _kinds([4.0, 1.0], a='main', c='spare'),
                    {'limit': pl.DataFrame({'kind': ['main', 'spare'], 'value': [6.0, 3.0]})},
                    id='a lookup',
                ),
                pytest.param(
                    named_spec(
                        'over_t',
                        {
                            'parameters': {'load': {'dims': ['t']}},
                            'constraints': {
                                'c': {'dims': ['t'], 'expression': 'x >= shift(load, along=t, offset=1, edge=5)'}
                            },
                        },
                    ),
                    {'t': [0, 1, 2], 'load': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 2.0, 3.0]})},
                    {'load': pl.DataFrame({'t': [0, 1, 2], 'value': [4.0, 5.0, 6.0]})},
                    id='a shift',
                ),
            ],
        )
        def test_a_parameter_read_with_a_number_written_where_it_has_no_row_is_built_again(
            self, linear, spec, data, change
        ):
            """A fill that is not zero is a number the parameter's values do not scale, and no variable takes one."""
            with sps.build(spec, data) as model, sps.build(spec, data | change) as reference:
                model.update(change)
                _same_tables(model._built.tables, reference._built.tables)
            assert not linear, 'a parameter under a nonzero fill was put on the standing build'

        def test_a_build_between_two_updates_of_one_parameter_reads_it_again(self, linear):
            """`on` decides which columns `p` has, so what the first update of `cap` read names indices the build after it moved."""
            spec = override(UPDATE_ROLES, [{'variables': {'p': {'where': 'on > 0'}}}])
            after = _roles(on=[0.0, 1.0], cap=[4.0, 6.0])
            with sps.build(spec, UPDATE_ROLE_DATA) as model, sps.build(spec, UPDATE_ROLE_DATA | after) as reference:
                model.update(_roles(cap=[9.0, 8.0]))
                model.update(_roles(on=[0.0, 1.0]))
                model.update(_roles(cap=[4.0, 6.0]))
                _same_tables(model._built.tables, reference._built.tables)
            assert len(linear) == 2, 'each update of `cap` was put on the build that stood then'

        @pytest.mark.parametrize(
            ('first', 'steps'),
            [
                pytest.param(['a', 'b'], [['b', 'a'], ['b', 'a'], ['a', 'b']], id='a table'),
                pytest.param(None, [['b', 'a'], ['b', 'a'], ['a', 'b']], id='a table after a query'),
                pytest.param(['b', 'a'], [['a', 'b'], ['b', 'a']], id='a table built from out of label order'),
            ],
        )
        def test_every_update_after_one_with_its_rows_in_another_order_is_put_at_its_own_rows(
            self, linear, first, steps
        ):
            """The model keeps the rows in the order it was built from, so the next table is not compared with the caller's last order."""
            given = (
                UPDATE_ROLE_DATA['cap'].lazy() if first is None else pl.DataFrame({'generator': first, 'value': 9.0})
            )
            with sps.build(UPDATE_EVERY_ROLE, UPDATE_ROLE_DATA | {'cap': given}) as model:
                for step, generators in enumerate(steps):
                    change = {'cap': pl.DataFrame({'generator': generators, 'value': [3.0 + step, 7.0]})}
                    model.update(change)
                    with sps.build(UPDATE_EVERY_ROLE, UPDATE_ROLE_DATA | change) as reference:
                        _same_tables(model._built.tables, reference._built.tables)
            assert len(linear) == len(steps), 'every update gave numbers at the rows built from'

        @pytest.mark.parametrize('solved', [pytest.param(True, id='sent'), pytest.param(False, id='not sent')])
        @pytest.mark.parametrize(
            ('expression', 'changes'),
            [
                pytest.param(
                    'sum(p, over=generator) >= demand * sum(eff)',
                    [_roles(eff=[0.5, 0.5], cap=[3.0, 9.0]), _roles(demand=[9.0]), _roles(eff=[0.5, 0.75])],
                    id='a constant',
                ),
                pytest.param(
                    'sum(eff * on * p, over=generator) >= demand',
                    [_roles(eff=[0.0, 2.0], cap=[3.0, 9.0]), _roles(on=[2.0, 1.0]), _roles(eff=[0.5, 2.0])],
                    id='a coefficient that reaches zero and leaves it',
                ),
            ],
        )
        def test_parameters_multiplied_together_and_updated_in_turn_skip_the_build(
            self, linear, solver_name, expression, changes, solved
        ):
            """The model is linear in each of the two and not in both, so each update reads its own factors, and a bound the solver was not sent still reaches it."""
            spec = override(UPDATE_ROLES, [{'constraints': {'meet': {'expression': expression}}}])
            data = dict(UPDATE_ROLE_DATA)
            with sps.build(spec, data) as model:
                model.solve(solver_name=solver_name)
                for change in changes:
                    model.update(change)
                    data |= change
                    if solved or change is changes[-1]:
                        with sps.solve(spec, data, solver_name=solver_name) as fresh:
                            got = model.solve(solver_name=solver_name)
                            assert got.objective == pytest.approx(fresh.objective, rel=1e-9), 'as a fresh build answers'
                assert model.metrics().solver_instances == 1, 'every update went onto the loaded solver'
            assert len(linear) == len(changes), 'each update is linear in the parameters it gives'

        @pytest.mark.parametrize(
            ('dtype', 'value', 'refusal'),
            [
                pytest.param('int', 5.0, "arrived as 'float'", id='a float for whole numbers'),
                pytest.param('float', True, "arrived as 'bool'", id='a flag for a number'),
            ],
        )
        def test_a_value_of_a_type_the_parameter_does_not_take_is_refused_as_a_build_refuses_it(
            self, linear, dtype, value, refusal
        ):
            """Whole numbers serve a float, and that is the one type an update takes for another."""
            spec = override(UPDATE_ROLES, [{'parameters': {'demand': {'dtype': dtype}}}])
            with (
                sps.build(spec, UPDATE_ROLE_DATA | {'demand': 8}) as model,
                pytest.raises(sps.errors.DataError, match=refusal),
            ):
                model.update({'demand': value})
            assert not linear, 'a value a build refuses was put on the standing build'

        @pytest.mark.parametrize(
            'table',
            [
                pytest.param(
                    {'generator': ['b', 'b'], 'value': [8.0, 9.0]}, id='one coordinate twice and another left out'
                ),
                pytest.param({'generator': ['b', 'a', 'c'], 'value': [8.0, 9.0, 7.0]}, id='a label more'),
                pytest.param({'generator': [1, 0], 'value': [8.0, 9.0]}, id='labels of another type'),
                pytest.param({'plant': ['b', 'a'], 'value': [8.0, 9.0]}, id='another column'),
            ],
        )
        def test_a_table_that_is_not_the_same_rows_in_another_order_is_refused_as_a_build_refuses_it(
            self, linear, table
        ):
            """Only a table of the same coordinates is put in the standing order, so none loses a row or meets a polars error on the way to its refusal."""
            cap = pl.DataFrame(table)
            with pytest.raises(sps.errors.DataError) as built:
                sps.build(UPDATE_ROLES, UPDATE_ROLE_DATA | {'cap': cap})
            with sps.build(UPDATE_ROLES, UPDATE_ROLE_DATA) as model, pytest.raises(sps.errors.DataError) as updated:
                model.update({'cap': cap})
            assert str(updated.value) == str(built.value), 'the refusal a build gives'
            assert not linear, 'a table a build refuses was put on the standing build'

        def test_a_table_changed_in_place_after_it_was_passed_is_compared_with_what_was_read(self, linear):
            """The model keeps the table as it was read, so rows a caller reorders in place are put back in its order."""
            cap = pl.DataFrame({'generator': ['a', 'b'], 'value': [10.0, 10.0]})
            new = {'cap': pl.DataFrame({'generator': ['b', 'a'], 'value': [8.0, 9.0]})}
            with (
                sps.build(UPDATE_ROLES, UPDATE_ROLE_DATA | {'cap': cap}) as model,
                sps.build(UPDATE_ROLES, UPDATE_ROLE_DATA | new) as reference,
            ):
                cap.replace_column(0, new['cap'].get_column('generator'))
                cap.replace_column(1, new['cap'].get_column('value'))
                model.update({'cap': cap})
                _same_tables(model._built.tables, reference._built.tables)
            assert linear, 'the same rows in another order still skip the build'

        def test_an_archive_after_an_update_of_numbers_alone_holds_the_new_numbers(self, tmp_path):
            """The sources an archive stores are the ones the answer beside them was solved from."""
            with sps.build(UPDATE_ROLES, UPDATE_ROLE_DATA) as model:
                model.update(_roles(demand=[5.0])).solve(archive=tmp_path / 'updated.zip').close()
            stored = sps.read_inputs(tmp_path / 'updated.zip').sources['demand']
            assert stored.get_column('value').to_list() == [5.0], 'the demand the update gave, not the one built from'

        def test_an_update_of_numbers_alone_reads_nothing_again_where_every_dimension_is_in_memory(self, update_model):
            """A table in memory says what it said when it was read, so the update laps its check of the new numbers and nothing else of a tidy."""
            logged = update_model.timings().height
            update_model.update(_load(41.0, 81.0, 56.0, 96.0))
            steps = update_model.timings().slice(logged).select('phase', 'step').rows()
            assert steps == [('tidy', 'shape'), ('build', 'linear_update')], (
                'the numbers checked, then put on the build'
            )

        @pytest.mark.parametrize(
            ('generators', 'skips'),
            [
                pytest.param(['a', 'b'], True, id='the rows it had'),
                pytest.param(['b', 'a'], True, id='rows in another order'),
                pytest.param(['a'], False, id='a row less'),
            ],
        )
        def test_a_parameter_given_as_a_file_is_read_again_and_compared_with_the_rows_built_from(
            self, linear, tmp_path, generators, skips
        ):
            """A file can change between two updates with nothing to say so, so it is read, and only new numbers at the rows built from skip the build."""
            path = tmp_path / 'cap.parquet'
            UPDATE_ROLE_DATA['cap'].write_parquet(path)
            rewritten = pl.DataFrame({'generator': generators, 'value': [9.0, 8.0][: len(generators)]})
            spec = override(UPDATE_ROLES, [{'parameters': {'cap': {'missing': 'absent'}}}])
            with (
                sps.build(spec, UPDATE_ROLE_DATA | {'cap': path}) as model,
                sps.build(spec, UPDATE_ROLE_DATA | {'cap': rewritten}) as reference,
            ):
                rewritten.write_parquet(path)
                model.update({'cap': path})
                _same_tables(model._built.tables, reference._built.tables)
            assert bool(linear) is skips, f'the update {"skipped" if linear else "ran"} the build'

        def test_a_dimension_given_as_a_file_that_still_says_the_same_keeps_the_standing_build(self, linear, tmp_path):
            """The file is read again at each update, as a build reads it, and its labels are the ones built from."""
            path = tmp_path / 'generator.parquet'
            pl.DataFrame({'generator': UPDATE_ROLE_GENERATORS}).write_parquet(path)
            change = _roles(cap=[9.0, 8.0])
            with (
                sps.build(UPDATE_ROLES, UPDATE_ROLE_DATA | {'generator': path}) as model,
                sps.build(UPDATE_ROLES, UPDATE_ROLE_DATA | change) as reference,
            ):
                model.update(change)
                _same_tables(model._built.tables, reference._built.tables)
            assert linear, 'the labels are as they were read, so the numbers went on the standing build'

        def test_a_dimension_file_gone_at_an_update_releases_the_model_as_a_refused_build_does(self, tmp_path):
            """The update reads the file again and cannot, so it raises what a build raises and leaves no stale model."""
            path = tmp_path / 'generator.parquet'
            pl.DataFrame({'generator': UPDATE_ROLE_GENERATORS}).write_parquet(path)
            with sps.build(UPDATE_ROLES, UPDATE_ROLE_DATA | {'generator': path}) as model:
                path.unlink()
                with pytest.raises(Exception, match=r'generator\.parquet'):
                    model.update(_roles(cap=[9.0, 8.0]))
                assert model._built is None, 'a model whose dimension can no longer be read still stands'

        def test_a_column_after_a_column_is_put_at_the_rows_the_model_was_built_from(self):
            """A column lists its values in label order, and the model keeps the rows of a table that listed them in another (#2515)."""
            data = UPDATE_ROLE_DATA | {'cap': pl.DataFrame({'generator': ['b', 'a'], 'value': [10.0, 10.0]})}
            last = {'cap': pl.Series([4.0, 8.0])}
            with sps.build(UPDATE_ROLES, data) as model, sps.build(UPDATE_ROLES, data | last) as reference:
                model.update({'cap': pl.Series([3.0, 7.0])})
                model.update(last)
                _same_tables(model._built.tables, reference._built.tables)

        def test_a_factor_too_large_to_hold_is_left_to_a_build(self, linear):
            """`on * on` is infinite where `eff * on * on` is not, and a build multiplies in the order written (#2515)."""
            spec = override(
                UPDATE_ROLES,
                [{'constraints': {'meet': {'expression': 'sum(eff * on * on * p, over=generator) >= demand'}}}],
            )
            data = UPDATE_ROLE_DATA | _roles(eff=[1e-300, 1e-300], on=[1e200, 1e200])
            change = _roles(eff=[2e-300, 3e-300])
            with sps.build(spec, data) as model, sps.build(spec, data | change) as reference:
                model.update(change)
                _same_tables(model._built.tables, reference._built.tables)
            assert not linear, 'a factor that is not finite was put on the standing build'

        def test_an_update_interrupted_while_its_numbers_are_computed_releases_the_model(self, monkeypatch):
            """The sources already hold the new values, so a standing build left behind would answer for the old ones (#2515)."""

            def interrupted(*args):
                raise KeyboardInterrupt

            monkeypatch.setattr(linear_update.LinearUpdate, 'numbers', interrupted)
            with sps.build(UPDATE_ROLES, UPDATE_ROLE_DATA) as model:
                with pytest.raises(KeyboardInterrupt):
                    model.update(_roles(cap=[9.0, 8.0]))
                assert model._built is None, 'a model whose update was interrupted still stands'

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

            def stop_after_one(self, tables, moved):
                first = replace(
                    moved,
                    coefficient_rows=moved.coefficient_rows[:1],
                    coefficient_cols=moved.coefficient_cols[:1],
                    coefficients=moved.coefficients[:1],
                )
                push(self, tables, first)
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
            """One digest per solve after a build, and the fast path still holds (#1608)."""
            taken = _hashes(monkeypatch)
            update_model.solve()
            update_model.update(_load(10.0, 20.0, 30.0, 40.0) | {'snapshot': UPDATE_SNAPSHOTS}).solve()
            assert update_model.metrics().solver_instances == 1, 'a pushable update still takes the fast path'
            assert len(taken) == 2, (
                f'two solves take two digests — the outgoing model at the rebuild and the incoming one at the '
                f'comparison — and not {len(taken)}'
            )

            update_model.update(_load(11.0, 21.0, 31.0, 41.0) | {'snapshot': UPDATE_SNAPSHOTS}).solve()
            assert update_model.metrics().solver_instances == 1, 'and again'
            assert len(taken) == 3, f'each further solve adds one, not two: {len(taken)} after three solves'

        def test_an_update_of_numbers_alone_hashes_the_model_once_however_often_it_is_given(
            self, update_model, monkeypatch
        ):
            """The solver hashes the model it loaded when a parameter is first updated, which lets go of its tables, and no update after compares a digest."""
            taken = _hashes(monkeypatch)
            update_model.solve()
            for load in (_load(10.0, 20.0, 30.0, 40.0), _load(11.0, 21.0, 31.0, 41.0), _load(12.0, 22.0, 32.0, 42.0)):
                update_model.update(load).solve()
            assert update_model.metrics().solver_instances == 1, 'new numbers are pushed onto the loaded solver'
            assert len(taken) == 1, f'three updates of numbers alone took {len(taken)} digests'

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

    class TestWhatAnUpdateReadsAgain:
        def test_the_entries_an_update_of_numbers_names_are_read_once_however_often_it_is_given(
            self, update_model, monkeypatch
        ):
            """The first update of `load` reads `power_balance` for its base and factors, and each one after is arithmetic on what that read."""
            real = assembly.Assembly._constant_and_coefficients
            read: list[str] = []

            def spy(self, name, *args):
                read.append(name)
                return real(self, name, *args)

            monkeypatch.setattr(assembly.Assembly, '_constant_and_coefficients', spy)
            for load in (_load(41.0, 81.0, 56.0, 96.0), _load(42.0, 82.0, 57.0, 97.0), _load(43.0, 83.0, 58.0, 98.0)):
                update_model.update(load)
            assert read == ['power_balance'], f'three updates of `load` read {read}'
