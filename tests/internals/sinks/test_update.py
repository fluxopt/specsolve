"""Re-solving one built model with new numbers: an update answers what a fresh build answers, on a kept solver or not.

`metrics().solver_instances` says which; the one case that is a build alone is in ``frozen/update.yaml``.
"""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest
import yaml
from mathspec import to_spec
from polars.testing import assert_frame_equal

import specsolve as sps
from specsolve import _api, _encoding, _sources
from specsolve._engine import assembly
from specsolve._names import COL
from specsolve._sinks import SOLVERS
from specsolve._sinks.tables import SinkTables
from specsolve._sources import attachable
from tests.conftest import (
    UPDATE_COORDINATES,
    UPDATE_GENERATORS,
    UPDATE_SNAPSHOTS,
    expanded,
    override,
    port_sources,
    update_sources,
)
from tests.models import (
    KNAPSACK,
    UPDATE_PER_ROW,
    UPDATE_REACH,
    UPDATE_ROLE_DATA,
    UPDATE_ROLE_GENERATORS,
    UPDATE_ROLES,
    update_reach_sources,
    update_reaching,
)

if TYPE_CHECKING:
    from pathlib import Path


def _load(*values: float) -> dict[str, pl.DataFrame]:
    return {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': list(values)})}


def _roles(**values: list[float]) -> dict[str, pl.DataFrame]:
    """`UPDATE_ROLE_DATA`'s tables with new numbers at the coordinates they had."""
    return {name: UPDATE_ROLE_DATA[name].with_columns(pl.Series('value', value)) for name, value in values.items()}


#: A Benders master: appending cuts grows a dimension, the rows the solver holds with it.
MASTER = yaml.safe_load("""
dimensions: {generator: {dtype: str}, cut: {dtype: int}}
parameters: {invest: {dims: [generator]}, cut_const: {dims: [cut]}, cut_slope: {dims: [cut, generator]}}
variables: {cap: {dims: [generator], bounds: {lower: 0, upper: 100}}, theta: {dims: [], bounds: {lower: 0}}}
constraints:
  optimality_cut: {dims: [cut], expression: 'theta >= cut_const + sum(cut_slope * cap, over=generator)'}
objective: {sense: minimize, expression: 'sum(cap * invest) + theta'}
""")


def _cuts(n: int) -> dict[str, Any]:
    slopes = [(i, g, -5.0 * (i + 1)) for i in range(n) for g in ('wind', 'gas')]
    return {
        'cut': list(range(n)),
        'cut_const': pl.DataFrame({'cut': list(range(n)), 'value': [500.0 * (i + 1) for i in range(n)]}),
        'cut_slope': pl.DataFrame(slopes, schema=['cut', 'generator', 'value'], orient='row'),
    }


def _by_generator(name: str, *values: float) -> dict[str, pl.DataFrame]:
    return {name: pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': list(values)})}


def _reach(north: str, south: str, a: float = 1.0) -> dict[str, pl.DataFrame]:
    """The plants each zone is reached by, one letter each, every coefficient 1 but `a`'s in the north."""
    served = [('north', p, a if p == 'a' else 1.0) for p in north] + [('south', p, 1.0) for p in south]
    return {'reach': update_reaching(*served)}


def _case(model: str, dispatch_yaml: Path) -> tuple[Any, dict[str, Any]]:
    """The rung's model and the sources that build it, labels included."""
    dispatch = update_sources() | UPDATE_COORDINATES
    if model == 'derated':
        spec = yaml.safe_load(dispatch_yaml.read_text())
        spec['parameters']['derate'] = {'dims': ['generator'], 'missing': 1}
        spec['constraints']['derated'] = {
            'dims': ['snapshot', 'generator'],
            'where': 'derate',
            'expression': 'p <= derate * p_max',
        }
        return spec, dispatch | {'derate': pl.DataFrame({'generator': ['gas'], 'value': [0.5]})}
    invest = pl.DataFrame({'generator': ['wind', 'gas'], 'value': [90.0, 30.0]})
    return {
        'dispatch': (dispatch_yaml, dispatch),
        'reach': (UPDATE_REACH, update_reach_sources()),
        'per_row': (UPDATE_PER_ROW, UPDATE_ROLE_DATA),
        'master': (MASTER, {'generator': ['wind', 'gas'], 'invest': invest} | _cuts(1)),
        'knapsack': KNAPSACK.inputs,
    }[model]


#: Each rung of the update contract: the model it moves, what changes, and whether the loaded solver may be kept.
#: `p_max` gates ``where: p_max > 0`` and bounds the variable, so whether it is structural depends on its values.
#: `derate` is `missing: 1` with a row for `gas` alone, so `where: derate` caps only `gas`, after the update too. A
#: coefficient at 0.8 leaves `a` alone cheapest in the north: at 0.5 it would tie `b`, and a warm solve and a cold one
#: may stop at either optimum.
RUNGS = [
    pytest.param('dispatch', _load(10.0, 20.0, 30.0, 40.0), True, id='constant'),
    pytest.param('dispatch', _by_generator('cost', 9.0, 2.0, 1.0), True, id='objective'),
    pytest.param('dispatch', _by_generator('p_max', 80.0, 70.0, 90.0), True, id='bounds'),
    pytest.param('dispatch', _by_generator('p_max', 100.0, 60.0, 0.0), False, id='condition'),
    pytest.param('derated', _load(41.0, 81.0, 56.0, 96.0), True, id='a filled parameter keeps its coordinates'),
    pytest.param('reach', {'levy': pl.DataFrame({'value': [500.0]})}, True, id='objective constant'),
    pytest.param('reach', _reach('ab', 'cd', a=0.8), True, id='a coefficient moved'),
    pytest.param('reach', _reach('cd', 'ab'), False, id='a coefficient changed column'),
    pytest.param('reach', _reach('a', 'bcd'), False, id='a coefficient changed row'),
    pytest.param('per_row', _roles(eff=[2.0, 1.0]), True, id='a coefficient in a later row'),
    pytest.param('master', _cuts(3), False, id='a dimension grown'),
    pytest.param('knapsack', {'capacity': pl.DataFrame({'value': [9.0]})}, True, id='integer'),
]


def _answer(result: Any, variables: list[str]) -> tuple[float, list[list[tuple[Any, ...]]]]:
    return result.objective, [result.primal(name).rows() for name in variables]


class TestAnUpdateAnswersWhatAFreshBuildAnswers:
    @pytest.mark.parametrize(('model_name', 'change', 'keeps'), RUNGS)
    def test_an_update_answers_what_a_fresh_build_answers_and_its_undoing_the_first(
        self, dispatch_yaml, model_name, change, keeps, solver_name
    ):
        """The fast path is taken exactly when the structure stayed the same, and the way back restores every number."""
        spec, given = _case(model_name, dispatch_yaml)
        program = to_spec(spec).program
        priced = [] if any(v.domain != 'continuous' for v in program.variables.values()) else list(program.constraints)
        with (
            sps.solve(spec, {**given, **change}, solver_name=solver_name) as reference,
            sps.build(spec, given) as model,
        ):
            first = _answer(model.solve(solver_name=solver_name), list(program.variables))
            assert model.metrics().solver_instances == 1, 'the first solve has nothing loaded to keep'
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
            if keeps:
                assert model.metrics().solver_instances == 1, 'each update moved only numbers, so the solver stayed'

    def test_each_answer_of_a_repeated_update_is_its_own(self, update_model):
        """The loop `update` exists for, where a result owns its read-back and a released model still says its size."""
        before = update_model.solve()
        seen = update_model.metrics()
        assert (seen.columns, seen.rows) == (len(UPDATE_SNAPSHOTS) * len(UPDATE_GENERATORS), len(UPDATE_SNAPSHOTS)), (
            'one column per generator and snapshot, one row per snapshot'
        )
        assert seen.nonzeros == seen.columns, 'one balance row per snapshot, one coefficient per generator in it'
        assert update_model.diagnostics().omissions.is_empty(), 'every declared row reached the solver'
        kept, prices = before.primal('p'), before.dual('power_balance')
        sibling = update_model.solve()

        served = []
        for scale in (0.5, 1.0, 1.5):
            after = update_model.update(_load(*[40.0 * scale] * len(UPDATE_SNAPSHOTS))).solve()
            served.append(after.primal('p')['value'].sum())
            assert after.objective != before.objective, 'another load moves the optimum, so the answers differ'
        assert served == sorted(served), f'{served} — more load must dispatch more power'
        assert update_model.metrics().solver_instances == 1, 'a scaled constant moves no solver index'
        assert before.primal('p').equals(kept), 'the old result still reads, and reads its own build'
        assert before.dual('power_balance').equals(prices), 'its duals too'

        before.close()
        assert sibling.primal('p').height > 0, 'closing a result never touches a sibling'
        assert update_model.solve().primal('p').height > 0, 'nor the model, which is still there to solve'
        update_model.close()
        assert update_model.metrics().nonzeros == seen.nonzeros, 'a released model still says how big it was'

    def test_a_solve_asking_for_other_options_loads_the_model_again(self, update_model, solver_name):
        """Options are recorded at the load, so they are part of what may be kept."""
        option = {'highs': 'time_limit', 'gurobi': 'TimeLimit', 'xpress': 'timelimit'}[solver_name]
        update_model.solve(solver_name=solver_name, solver_options={option: 60.0})
        update_model.solve(solver_name=solver_name, solver_options={option: 120.0})
        assert update_model.metrics().solver_instances == 2, 'a solver told the first options cannot be told others'
        update_model.solve(solver_name=solver_name, solver_options={option: 120.0})
        assert update_model.metrics().solver_instances == 2, 'the same options ask for the model the solver holds'

    def test_a_coefficient_pushed_in_place_reaches_highs_as_given_and_one_below_its_cut_warns(self):
        """Only a last-bit difference stays as loaded, and a drop is said on a push as on a load."""
        spec = yaml.safe_load("""
        parameters: {a: {dims: []}}
        variables: {x: {dims: [], bounds: {lower: 0}}}
        constraints: {c: {dims: [], expression: 'a * x >= 0.001'}}
        objective: {sense: minimize, expression: x}
        """)
        with sps.build(spec, {'a': pl.DataFrame({'value': [1.0]})}) as model:
            model.solve().close()
            model.update({'a': pl.DataFrame({'value': [1.0 + 1e-9]})}).solve().close()
            assert list(model._solver.handle.getLp().a_matrix_.value_) == [1.0 + 1e-9], 'a 1e-9 change reached HiGHS'
            with pytest.warns(sps.errors.SpecsolveWarning, match=r'drops 1 constraint coefficient.*5e-13.*1e-12'):
                model.update({'a': pl.DataFrame({'value': [5e-13]})}).solve().close()
            assert model.metrics().solver_instances == 1, 'each coefficient went in place, not by a load'


FLEET = yaml.safe_load("""
dimensions: {generator: {dtype: str}}
parameters: {cap: {dims: [generator]}, demand: {dims: []}}
variables: {p: {dims: [generator], bounds: {lower: 0, upper: cap}}}
constraints: {meet: {dims: [], expression: 'sum(p, over=generator) >= demand'}}
objective: {sense: minimize, expression: 'sum(p)'}
""")


def _one_shot(source: str) -> dict[str, Any]:
    """`FLEET`'s generators and caps, with the labels or the caps as a source that can be read once."""
    cap = pl.DataFrame({'generator': ['a', 'b'], 'value': [10.0, 10.0]})
    if source == 'labels':
        return {'generator': iter(['a', 'b']), 'cap': cap}
    pa = pytest.importorskip('pyarrow')
    table = cap.to_arrow()
    return {'generator': ['a', 'b'], 'cap': pa.RecordBatchReader.from_batches(table.schema, table.to_batches())}


class TestWhatAnUpdateTakesAndRefuses:
    @pytest.mark.parametrize(
        ('change', 'refusal'),
        [
            pytest.param({'p_maxx': 1}, 'p_maxx', id='a-source-the-model-does-not-declare'),
            pytest.param({'snapshots': [0]}, 'snapshots', id='labels-the-model-does-not-declare'),
            pytest.param({'snapshot': [0, 1, 2]}, "parameter 'load' has label", id='a-label-an-unchanged-source-names'),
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

    @pytest.mark.parametrize(
        ('labels', 'refusal'),
        [
            pytest.param(['gas', 'wind', 'solar'], None, id='reordered'),
            pytest.param(['wind', 'gas'], "parameter 'cost' has label", id='short-of-a-label'),
        ],
    )
    def test_an_update_after_a_dimension_file_is_rewritten_answers_what_a_fresh_build_does(
        self, dispatch_yaml, tmp_path, labels, refusal
    ):
        """A dimension file rewritten in place counts as changed, where `cost` and `p_max` kept the old labels' type."""
        path = tmp_path / 'generator.parquet'
        pl.DataFrame({'generator': UPDATE_GENERATORS}).write_parquet(path)
        data = update_sources() | {'snapshot': UPDATE_SNAPSHOTS, 'generator': path}
        load = _load(41.0, 81.0, 56.0, 96.0)
        with sps.build(dispatch_yaml, data) as model:
            pl.DataFrame({'generator': labels}).write_parquet(path)
            if refusal is not None:
                with pytest.raises(sps.errors.DataError, match=refusal):
                    model.update(load)
                return
            with sps.build(dispatch_yaml, data | load) as fresh:
                expected = fresh.solve().objective
            assert model.update(load).solve().objective == pytest.approx(expected), 'as a fresh build answers'

    @pytest.mark.parametrize('source', ['labels', 'parameter-record-batch-reader'])
    def test_an_update_keeps_a_one_shot_source_it_does_not_replace(self, source):
        """An update read every source again, so a one-shot source the build had spent came back empty."""
        with sps.build(FLEET, _one_shot(source) | {'demand': pl.DataFrame({'value': [8.0]})}) as model:
            assert model.solve().objective == pytest.approx(8.0), 'the demand, met from the generators the build read'
            updated = model.update({'demand': pl.DataFrame({'value': [9.0]})}).solve()
            assert updated.objective == pytest.approx(9.0), 'the new demand, met from the generators the build read'

    @pytest.mark.parametrize(
        ('then', 'error', 'match'),
        [
            pytest.param('solve', sps.errors.SpecsolveError, 'no built model to hand over', id='nothing-half-built'),
            pytest.param('update', sps.errors.DataError, 'load', id='the-refused-source-is-read-again'),
        ],
    )
    def test_after_an_update_that_cannot_build(self, update_model, then, error, match):
        """A failure releases the model, and the refused `load` is still its source, as a fresh build's would be."""
        update_model.solve()
        with pytest.raises(sps.errors.DataError):
            update_model.update({'load': pl.DataFrame({'snapshot': [0, 0, 1], 'value': [1.0, 2.0, 3.0]})})
        with pytest.raises(error, match=match):
            if then == 'solve':
                update_model.solve()
            else:
                update_model.update({'cost': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [9.0, 2.0, 1.0]})})

    @pytest.mark.parametrize(
        ('spec', 'data', 'change'),
        [
            pytest.param(
                yaml.safe_load("""
                dimensions: {t: {dtype: int, ordered: true}}
                parameters: {a: {dims: [t], missing: 0}, cap: {dims: [t]}, eff: {dims: [t]}}
                variables: {x: {dims: [t], bounds: {lower: 0}}}
                constraints: {limit: {dims: [t], expression: 'a * x <= cap / eff'}}
                objective: {sense: maximize, expression: 'sum(x)'}
                """),
                {'t': [0, 1, 2], 'a': pl.DataFrame({'t': [0, 1], 'value': [1.0, 1.0]})}
                | {name: pl.DataFrame({'t': [0, 1, 2], 'value': [v] * 3}) for name, v in (('cap', 5.0), ('eff', 1.0))},
                {'eff': pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 1.0, 0.0]})},
                id='new-numbers-on-a-row-the-build-dropped',
            ),
            pytest.param(
                override(UPDATE_ROLES, **{'constraints.meet.expression': 'sum(p / eff, over=generator) >= demand'}),
                UPDATE_ROLE_DATA,
                _roles(eff=[0.0, 2.0]),
                id='a-divisor-falling-to-zero',
            ),
        ],
    )
    def test_an_update_refuses_what_a_fresh_build_refuses_in_its_words(self, spec, data, change):
        """`p / eff` read again on the old indices still refuses a zero divisor, even on a row `a` left out."""
        with pytest.raises(sps.errors.DataError, match='eff') as fresh:
            sps.build(spec, data | change)
        with sps.build(spec, data) as model, pytest.raises(sps.errors.DataError) as updated:
            model.update(change)
        assert str(updated.value) == str(fresh.value), 'the update refuses what a fresh build refuses, in its words'


#: `tsp_mtz` walks nowhere: gr17's branch-and-bound is seconds a solve, and the other discrete ports reach its paths.
TOO_SLOW_TO_WALK = {'tsp_mtz'}

#: `transport_modes` prices `d1_c1_road` and `d2_c2_rail` alike, so once scaled its optimum is at more than one vertex.
ALTERNATE_OPTIMA = {'transport_modes'}

#: An investment optimum sits on a kink of the value of capacity, so how its rent splits is a free dual ray.
NONUNIQUE_PRICES: dict[str, set[str]] = {'multi_period': {'within_cap'}}


def _declared(port: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """The port's spec and its sources less the names it never declares, which `update` refuses and `build` ignores."""
    spec = expanded(port['spec'])
    return spec, {name: value for name, value in port_sources(port['name']).items() if name in attachable(spec.program)}


def _scaled(given: dict[str, Any], by: float) -> dict[str, Any]:
    """*given* with every dimensioned real-valued table scaled: a scalar is as often a formulation constant."""
    return {
        name: value.with_columns(pl.col('value') * by)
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


def _same_tables(got: Any, want: Any, where: str) -> None:
    """Two sets of sink tables hold the same model: every table alike, a sum in another order alike to its last bits."""
    for table in ('cols', 'rows', 'matrix', 'qmatrix', 'quad', 'sos'):
        assert_frame_equal(getattr(got, table), getattr(want, table), rel_tol=1e-12, abs_tol=0.0)
    assert_frame_equal(got.obj.sort(COL), want.obj.sort(COL), rel_tol=1e-12, abs_tol=0.0)
    assert (got.row_starts == want.row_starts).all(), f'{where}: the matrix rows start elsewhere'
    assert (got.column_count, got.row_count) == (want.column_count, want.row_count), f'{where}: another shape'
    assert got.objective_constant == pytest.approx(want.objective_constant, rel=1e-12), f'{where}: another constant'


def _same_diagnostics(model: Any, reference: Any, where: str) -> None:
    """Two models report the same shape and the same ranges, an entry at a time in build order."""
    shapes = [(m.columns, m.rows, m.nonzeros) for m in (model.metrics(), reference.metrics())]
    assert shapes[0] == shapes[1], f'{where}: another shape'
    got, want = model.diagnostics(), reference.diagnostics()
    for table in ('omissions', 'sparse_parameters', 'coefficient_range', 'bound_range', 'constant_range'):
        assert_frame_equal(getattr(got, table), getattr(want, table), rel_tol=1e-12, abs_tol=0.0)
    assert got.objective_range == pytest.approx(want.objective_range, rel=1e-12), f'{where}: another objective range'


def _moved(given: Any) -> Any | None:
    """*given* with every number moved, keeping its sign, or ``None`` where it holds no number to move."""
    if isinstance(given, float):
        return given * 1.5
    if not isinstance(given, pl.DataFrame) or 'value' not in given.columns:
        return None
    dtype = given.schema['value']
    if dtype.is_float():
        return given.with_columns(pl.col('value') * 1.5)
    if dtype.is_integer():
        return given.with_columns(pl.col('value') * 2)
    return None


def _first_difference(got: Any, expected: Any, path: Path) -> str | None:
    """The first line where the files *got* and *expected* write part, or ``None`` where they write the same file."""
    got.write(path / 'got.lp')
    expected.write(path / 'expected.lp')
    lines = [(path / name).read_text().splitlines() for name in ('got.lp', 'expected.lp')]
    for number, (a, b) in enumerate(zip(*lines, strict=False), start=1):
        if a != b:
            return f'line {number}: {a!r}, a fresh build writes {b!r}'
    return None if len(lines[0]) == len(lines[1]) else f'{len(lines[0])} lines, a fresh build writes {len(lines[1])}'


class TestAPortUpdatedAnswersWhatAFreshBuildAnswers:
    def test_each_number_of_a_port_updated_in_turn_writes_what_a_fresh_build_writes(self, port, tmp_path) -> None:
        """Each numeric parameter moved in turn on one model, then all put back in one update: a fresh build's LP file."""
        spec = expanded(port['spec'])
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

    def test_a_walk_of_updates_answers_what_a_fresh_build_answers(self, port):
        """Three scalings, each updated off the state the last left; 1.0 first, since only a same hash is fast."""
        if port['name'] in TOO_SLOW_TO_WALK:
            pytest.skip(f'{port["name"]} is too slow to walk — see TOO_SLOW_TO_WALK')
        spec, given = _declared(port)
        with sps.build(spec, given) as model:
            model.solve()
            for step, factor in enumerate([1.0, 1.25, 0.8]):
                change = _scaled(given, factor)
                where = f'{port["name"]} x{factor}'
                with sps.solve(spec, change) as reference:
                    got = model.update(change).solve(start=None)
                    assert got.termination_condition == reference.termination_condition, f'{where}: terminated'
                    assert got.has_primal == reference.has_primal, f'{where}: one left values and the other did not'
                    if reference.has_primal:
                        assert got.objective == pytest.approx(reference.objective), f'{where}: a different optimum'
                        wanted = _prices(reference, spec.program)
                        assert (_prices(got, spec.program) is None) == (wanted is None), f'{where}: one is priced'
                        unique = port['name'] not in ALTERNATE_OPTIMA
                        for name in spec.program.variables:
                            _alike_by_coordinate(
                                got.primal(name),
                                reference.primal(name),
                                values=wanted is not None and unique,
                                where=f'{where} {name}',
                            )
                        for name in wanted or {}:
                            exact = name not in NONUNIQUE_PRICES.get(port['name'], set())
                            _alike_by_coordinate(got.dual(name), wanted[name], values=exact, where=f'{where} {name}')
                if not step:
                    assert model.metrics().solver_instances == 1, 'the same numbers updated have to hash alike'

    def test_a_change_of_numbers_alone_hands_over_what_a_fresh_build_does(self, port):
        """Each real-valued parameter of a port changed alone gives a fresh build's tables and diagnostics."""
        if port['name'] in TOO_SLOW_TO_WALK:
            pytest.skip(f'{port["name"]} is too slow to walk — see TOO_SLOW_TO_WALK')
        spec, given = _declared(port)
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
                    _same_tables(model._built.tables, reference._built.tables, f'{port["name"]} {name}')
                    _same_diagnostics(model, reference, f'{port["name"]} {name}')
                model.update({name: value})


@pytest.fixture
def spliced(monkeypatch) -> list[bool]:
    """One entry per update that read new numbers onto the standing build rather than building again."""
    real = _api.spliced_model
    took: list[bool] = []
    monkeypatch.setattr(_api, 'spliced_model', lambda *args: took.append(True) or real(*args))
    return took


#: Where a coefficient changes, the loaded solver still loads again: it takes its matrix whole.
COEFFICIENT = 'sum(eff * p, over=generator) >= demand'

#: `cap` never exceeds 100, so `idle` holds no column and `unmet` no row; `floor` and `ceiling` feed only them.
IDLE = yaml.safe_load("""
dimensions: {g: {}}
parameters: {cap: {dims: [g]}, floor: {dims: [g]}, ceiling: {dims: [g]}}
variables:
  x: {dims: [g], bounds: {lower: 0, upper: cap}}
  idle: {dims: [g], where: cap > 100, bounds: {lower: 0, upper: ceiling}}
constraints: {unmet: {dims: [g], where: cap > 100, expression: x >= floor}}
objective: {sense: maximize, expression: sum(x)}
""")

#: `on` is false at every generator, so `used` is 0 and `unmet` is built with no variable: `0 <= floor`.
NO_VARIABLE_LEFT = yaml.safe_load("""
dimensions: {g: {}}
parameters: {floor: {dims: [g]}, 'on': {dims: [g], dtype: bool}}
variables: {x: {dims: [g], bounds: {lower: 0, upper: 10}}}
expressions: {used: {dims: [g], cases: {running: {when: 'on', expression: x}}, otherwise: '0'}}
constraints: {unmet: {dims: [g], expression: used <= floor}}
objective: {sense: maximize, expression: sum(x)}
""")


def _by_g(**values: Any) -> dict[str, Any]:
    """Tables over `g` = a, b, each holding one value at both."""
    return {'g': ['a', 'b']} | {
        name: pl.DataFrame({'g': ['a', 'b'], 'value': [value] * 2}) for name, value in values.items()
    }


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
                {'constraints.meet.expression': COEFFICIENT}, {'eff': [0.5, 2.0]}, True, 1, id='a coefficient'
            ),
            pytest.param(
                {
                    'constraints.meet.expression': COEFFICIENT,
                    'constraints.each': {'dims': ['generator'], 'expression': 'p <= cap'},
                },
                {'eff': [0.0, 2.0]},
                True,
                2,
                id='a coefficient to zero before another constraint',
            ),
            pytest.param(
                {'constraints.meet.expression': 'sum(p / eff, over=generator) >= demand'},
                {'eff': [0.5, 2.0]},
                True,
                1,
                id='a divisor',
            ),
            pytest.param({'variables.p.where': 'on > 0'}, {'on': [0.0, 1.0]}, False, 2, id='a variable where'),
            pytest.param(
                {'constraints.meet.where': 'demand > 10'}, {'demand': [15.0]}, False, 2, id='a constraint where'
            ),
            pytest.param(
                {'parameters.cap.missing': 'absent'},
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
        spec = override(UPDATE_ROLES, **entries)
        new = {
            name: _roles(**{name: value})[name]
            if name in UPDATE_ROLES['parameters'] and isinstance(value, list)
            else value
            for name, value in change.items()
        }
        with sps.build(spec, UPDATE_ROLE_DATA) as model, sps.build(spec, UPDATE_ROLE_DATA | new) as reference:
            model.solve()
            model.update(new)
            _same_tables(model._built.tables, reference._built.tables, str(change))
            assert model.solve().objective == pytest.approx(reference.solve().objective), 'a fresh build answers alike'
            assert bool(spliced) is skips, f'the update {"skipped" if spliced else "ran"} the build'
            assert model.metrics().solver_instances == loads, f'loaded {model.metrics().solver_instances} times'

    @pytest.mark.parametrize(
        ('spec', 'before', 'after', 'unread', 'constant_range'),
        [
            pytest.param(
                NO_VARIABLE_LEFT,
                _by_g(floor=1.0) | {'on': pl.DataFrame({'g': ['a', 'b'], 'value': [False, False]})},
                {'floor': _by_g(floor=4.0)['floor']},
                set(),
                [{'constraint': 'unmet', 'smallest': 4.0, 'largest': 4.0}],
                id='a-row-with-no-variable-reports-its-constant',
            ),
            pytest.param(
                IDLE,
                _by_g(floor=1.0, ceiling=5.0) | {'cap': pl.DataFrame({'g': ['a', 'b'], 'value': [2.0, 3.0]})},
                {'floor': _by_g(floor=0.5)['floor'], 'ceiling': _by_g(ceiling=9.0)['ceiling']},
                {'idle', 'unmet'},
                [],
                id='an-entry-without-an-index-is-read-for-nothing',
            ),
        ],
    )
    def test_a_splice_reports_and_reads_what_a_build_does(
        self, spliced, monkeypatch, spec, before, after, unread, constant_range
    ):
        """A row with no variable is in `constant_range`, and an entry that holds nothing has no share to query."""
        read: list[str] = []
        for method in ('_lhs_minus_rhs', '_bounds'):
            real = getattr(assembly.Assembly, method)

            def spied(self, name, *args, _real=real, **kwargs):
                read.append(name)
                return _real(self, name, *args, **kwargs)

            monkeypatch.setattr(assembly.Assembly, method, spied)
        with sps.build(spec, before) as model, sps.build(spec, before | after) as reference:
            read.clear()
            model.update(after)
            assert spliced, 'the numbers changed alone, so the update spliced them'
            _same_tables(model._built.tables, reference._built.tables, str(sorted(after)))
            _same_diagnostics(model, reference, str(sorted(after)))
            assert reference.diagnostics().constant_range.to_dicts() == constant_range, 'every row the solver gets'
        assert not unread & set(read), f'the splice read {sorted(set(read))}, which hold no index'

    @pytest.mark.parametrize(
        ('spec', 'data', 'change'),
        [
            pytest.param(
                yaml.safe_load("""
                dimensions: {t: {dtype: int, ordered: true}}
                parameters: {flag: {dims: [t], dtype: bool}}
                variables: {x: {dims: [t], bounds: {lower: 0, upper: 100}}}
                expressions: {scaled: {dims: [t], cases: {flagged: {when: flag, expression: 2 * x}}, otherwise: x}}
                constraints: {under: {dims: [t], expression: scaled <= 10}}
                objective: {sense: maximize, expression: sum(x)}
                """),
                {'t': [0, 1, 2, 3], 'flag': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [True, False, True, False]})},
                {'flag': pl.DataFrame({'t': [0, 1, 2, 3], 'value': [False, False, True, True]})},
                id='a cases condition over a variable',
            ),
            pytest.param(
                yaml.safe_load("""
                dimensions: {g: {dtype: str}, t: {dtype: int, ordered: true}}
                parameters: {lead: {dims: [g], dtype: int}}
                variables: {level: {dims: [g, t], bounds: {lower: 0, upper: 10}}, take: {dims: [g, t], bounds: {lower: 0, upper: 10}}}
                constraints: {link: {dims: [g, t], expression: 'take <= shift(level, along=t, offset=lead, edge=0)'}}
                objective: {sense: maximize, expression: 'sum(sum(take, over=g), over=t) - sum(sum(level, over=g), over=t)'}
                """),
                {'g': ['a', 'b'], 't': [0, 1, 2], 'lead': pl.DataFrame({'g': ['a', 'b'], 'value': [1, 1]})},
                {'lead': pl.DataFrame({'g': ['a', 'b'], 'value': [0, 1]})},
                id='a shift offset',
            ),
            pytest.param(
                override(UPDATE_ROLES, **{'parameters.cap.missing': 'absent'}),
                UPDATE_ROLE_DATA | {'cap': pl.DataFrame({'generator': ['a'], 'value': [8.0]})},
                {'cap': pl.DataFrame({'generator': ['b'], 'value': [8.0]})},
                id='as many coordinates but other ones',
            ),
            pytest.param(
                override(
                    UPDATE_ROLES,
                    **{'constraints.floor': {'dims': ['generator'], 'where': 'on > 0', 'expression': 'p >= 1'}},
                ),
                UPDATE_ROLE_DATA,
                _roles(on=[0.0, 0.0]),
                id='a flag the build settled in a constraint where',
            ),
            pytest.param(
                override(
                    UPDATE_ROLES,
                    **{
                        'expressions.charge': {
                            'dims': ['generator'],
                            'cases': {'cheap': {'when': 'on > 0', 'expression': 'price'}},
                            'otherwise': '3 * price',
                        },
                        'objective.expression': 'sum(p * charge)',
                    },
                ),
                UPDATE_ROLE_DATA,
                _roles(on=[0.0, 0.0]),
                id='a flag the build settled in a cases condition of the objective',
            ),
        ],
    )
    def test_a_change_that_decides_which_coefficients_exist_builds_in_full(self, spliced, spec, data, change):
        """A condition over variables, a shift's offset, a coordinate moved, or a flag the build wrote out of its program."""
        with sps.build(spec, data) as model, sps.build(spec, data | change) as reference:
            model.update(change)
            _same_tables(model._built.tables, reference._built.tables, str(change))
        assert not spliced, 'a parameter that decides which coefficients exist was read again on the old indices'

    @pytest.mark.parametrize(
        ('expression', 'eff'),
        [
            pytest.param('sum(eff * p * p, over=generator) <= demand', [0.5, 2.0], id='a-coefficient-of-a-square'),
            pytest.param('sum(eff * p + p * p, over=generator) >= demand', [0.5, 4.0], id='one-of-its-linear-part'),
        ],
    )
    def test_a_coefficient_of_a_quadratic_constraint_builds_in_full_and_loads_again(self, spliced, expression, eff):
        """A quadratic row goes to a sink whole, coefficients and all, so none of them is read again or pushed."""
        pytest.importorskip('gurobipy', reason='only the gurobi sink takes a quadratic constraint')
        spec = override(UPDATE_ROLES, **{'constraints.meet.expression': expression})
        with (
            sps.build(spec, UPDATE_ROLE_DATA) as model,
            sps.build(spec, UPDATE_ROLE_DATA | _roles(eff=eff)) as reference,
        ):
            model.solve('gurobi')
            got = model.update(_roles(eff=eff)).solve('gurobi').objective
            _same_tables(model._built.tables, reference._built.tables, 'eff on a quadratic row')
            assert got == pytest.approx(reference.solve('gurobi').objective, rel=1e-6), 'a fresh build answers alike'
            assert model.metrics().solver_instances == 2, 'a quadratic row whose coefficient changed was kept'
        assert not spliced, 'a quadratic row was read again on the old indices'


def _reach_tables(spec: Any) -> Any:
    with sps.build(spec, update_reach_sources()) as built:
        return built._built.tables


class TestWhenTheSolverIsLoadedAgain:
    @pytest.mark.parametrize(
        ('edited', 'count'),
        [
            pytest.param({'variables.p.domain': 'integer'}, None, id='a variable type'),
            pytest.param(
                {'constraints.meet.expression': 'sum(reach * p, over=plant) == demand'}, None, id='a comparison'
            ),
            pytest.param({'objective.sense': 'maximize'}, None, id='the sense'),
            pytest.param(None, 'column_count', id='the column count'),
            pytest.param(None, 'row_count', id='the row count'),
        ],
    )
    def test_the_digest_moves_where_no_rung_can_reach(self, edited, count):
        """A type, a comparison and the sense come from the YAML; the counts mark where one hashed vector ends."""
        tables = _reach_tables(UPDATE_REACH)
        if count is None:
            moved = _reach_tables(override(UPDATE_REACH, **edited))
        else:
            moved = replace(tables, **{count: getattr(tables, count) + 1})
        assert moved.structure != tables.structure, 'a model a re-solve may not be pushed onto has to hash differently'

    def test_a_digest_is_taken_once_per_solve_after_the_first_and_pins_no_old_model(self, update_model, monkeypatch):
        """No digest for one solve, the outgoing and the incoming one for the second, one more for each after (#1608)."""
        taken: list[int] = []
        real = SinkTables.structure.func
        monkeypatch.setattr(SinkTables, 'structure', property(lambda self: (taken.append(1), real(self))[1]))

        update_model.solve()
        assert taken == [], f'a first solve has nothing to compare against, so it hashed {len(taken)} time(s)'
        update_model.solve()
        assert len(taken) == 2, f'the outgoing model and the incoming one, not {len(taken)}'
        released = weakref.ref(update_model._built.tables.rows)
        update_model.update(_load(10.0, 20.0, 30.0, 40.0)).solve()
        gc.collect()
        assert released() is None, "the rebuilt-over model's rows are still reachable, so the solver kept a model"
        assert len(taken) == 3, f'each further solve adds one, not {len(taken) - 2}'
        update_model.update(_load(11.0, 21.0, 31.0, 41.0)).solve()
        assert len(taken) == 4, f'and again one, not {len(taken) - 3}'
        assert update_model.metrics().solver_instances == 1, 'a pushable update still takes the fast path'

    def test_a_push_that_raises_part_way_closes_and_drops_the_solver(self, monkeypatch, solver_name):
        """A solver whose push raised holds a stale copy, so it is closed once and the change undone pushes nothing."""
        member = SOLVERS[solver_name]
        change, close, closed = member._change_coefficients, member.close, []

        def stop_after_one(self, rows, cols, values):
            change(self, rows[:1], cols[:1], values[:1])
            raise KeyboardInterrupt

        def counted(self):
            closed.append(self)
            close(self)

        with sps.build(UPDATE_PER_ROW, UPDATE_ROLE_DATA) as model, sps.build(UPDATE_PER_ROW, UPDATE_ROLE_DATA) as fresh:
            model.solve(solver_name)
            with monkeypatch.context() as patched:
                patched.setattr(member, '_change_coefficients', stop_after_one)
                patched.setattr(member, 'close', counted)
                with pytest.raises(KeyboardInterrupt):
                    model.update(_roles(eff=[2.0, 2.0])).solve(solver_name)
            assert len(closed) == 1, 'the solver the push stopped on was closed once'
            got = model.update({'eff': UPDATE_ROLE_DATA['eff']}).solve(solver_name).objective
            assert got == pytest.approx(fresh.solve(solver_name).objective), 'a fresh build answers alike'


class TestWhatAnUpdateReadsAgain:
    @pytest.mark.parametrize(
        ('change', 'checked'),
        [
            pytest.param(_load(41.0, 81.0, 56.0, 96.0), {'load'}, id='a parameter alone'),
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
        """A parameter whose source and whose dimensions' labels an update leaves alone is neither shaped nor checked."""
        real = getattr(held, check)
        seen: list[str] = []

        def spy(name, *args, **kwargs):
            seen.append(name)
            return real(name, *args, **kwargs)

        monkeypatch.setattr(held, check, spy)
        update_model.update(change)
        assert set(seen) == checked, f'the update checked {sorted(seen)} again'

    def test_an_update_of_a_constant_reads_no_coefficient_again(self, update_model, monkeypatch):
        """A parameter that scales no variable changes no coefficient, so its constraint hands over no linear term."""
        real = assembly.Assembly._linear_query
        handed: list[int] = []

        def spy(self, placement, linear):
            handed.append(len(linear))
            return real(self, placement, linear)

        monkeypatch.setattr(assembly.Assembly, '_linear_query', spy)
        update_model.update(_load(41.0, 81.0, 56.0, 96.0))
        assert handed == [0], '`balance` reads `load` in its constant alone, and was handed no linear term'

    def test_an_update_interrupted_while_choosing_what_to_keep_reads_every_source_again(
        self, update_model, dispatch_yaml, monkeypatch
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
        with sps.build(dispatch_yaml, update_sources() | UPDATE_COORDINATES | load | cost) as fresh:
            expected = fresh.solve().objective
        assert update_model.solve().objective == pytest.approx(expected), 'the load given last, not the one built'
