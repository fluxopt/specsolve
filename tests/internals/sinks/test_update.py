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
from specsolve import _api
from specsolve._engine import assembly
from specsolve._names import InternalColumn
from specsolve._sinks import SOLVERS
from tests.conftest import (
    UPDATE_COORDINATES,
    UPDATE_GENERATORS,
    UPDATE_SNAPSHOTS,
    override,
    port_sources,
    update_sources,
)
from tests.fixtures import expanded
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

    def test_a_solve_asking_for_other_options_loads_the_model_again(self, update_model):
        """Options are recorded at the load, so they are part of what may be kept."""
        update_model.solve(solver_options={'time_limit': 60.0})
        update_model.solve(solver_options={'time_limit': 120.0})
        assert update_model.metrics().solver_instances == 2, 'a solver told the first options cannot be told others'
        update_model.solve(solver_options={'time_limit': 120.0})
        assert update_model.metrics().solver_instances == 2, 'the same options ask for the model the solver holds'

    def test_a_coefficient_reaches_highs_as_given_down_to_its_cut_and_one_below_it_warns(self):
        """HiGHS holds a coefficient below its own default cut; only a last-bit difference stays as loaded."""
        spec = yaml.safe_load("""
        parameters: {a: {dims: []}}
        variables: {x: {dims: [], bounds: {lower: 0}}}
        constraints: {c: {dims: [], expression: 'a * x >= 0.001'}}
        objective: {sense: minimize, expression: x}
        """)
        with sps.build(spec, {'a': pl.DataFrame({'value': [5e-10]})}) as model:
            model.solve().close()
            assert list(model._solver.handle.getLp().a_matrix_.value_) == [5e-10], 'held below the default of 1e-9'
            model.update({'a': pl.DataFrame({'value': [1.0]})}).solve().close()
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


class TestWhatAnUpdateTakesAndRefuses:
    @pytest.mark.parametrize(
        ('change', 'refusal'),
        [
            pytest.param({'p_maxx': 1}, 'p_maxx', id='a-source-the-model-does-not-declare'),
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

    def test_an_update_after_a_dimension_file_is_rewritten_short_of_a_label_is_refused(self, dispatch_yaml, tmp_path):
        """A dimension file rewritten in place counts as changed, where `cost` and `p_max` kept the old labels."""
        path = tmp_path / 'generator.parquet'
        pl.DataFrame({'generator': UPDATE_GENERATORS}).write_parquet(path)
        with sps.build(dispatch_yaml, update_sources() | {'snapshot': UPDATE_SNAPSHOTS, 'generator': path}) as model:
            pl.DataFrame({'generator': ['wind', 'gas']}).write_parquet(path)
            with pytest.raises(sps.errors.DataError, match="parameter 'cost' has label"):
                model.update(_load(41.0, 81.0, 56.0, 96.0))

    def test_an_update_keeps_a_one_shot_source_it_does_not_replace(self):
        """An update read every source again, so a one-shot source the build had spent came back empty."""
        cap = pl.DataFrame({'generator': ['a', 'b'], 'value': [10.0, 10.0]})
        with sps.build(
            FLEET, {'generator': iter(['a', 'b']), 'cap': cap, 'demand': pl.DataFrame({'value': [8.0]})}
        ) as model:
            assert model.solve().objective == pytest.approx(8.0), 'the demand, met from the generators the build read'
            updated = model.update({'demand': pl.DataFrame({'value': [9.0]})}).solve()
            assert updated.objective == pytest.approx(9.0), 'the new demand, met from the generators the build read'

    def test_after_an_update_that_cannot_build_nothing_half_built_is_handed_over(self, update_model):
        update_model.solve()
        with pytest.raises(sps.errors.DataError):
            update_model.update({'load': pl.DataFrame({'snapshot': [0, 0, 1], 'value': [1.0, 2.0, 3.0]})})
        with pytest.raises(sps.errors.SpecsolveError, match='no built model to hand over'):
            update_model.solve()

    def test_an_update_refuses_a_divisor_falling_to_zero_in_a_fresh_builds_words(self):
        """`p / eff` read again on the old indices still refuses a zero divisor."""
        spec = override(UPDATE_ROLES, **{'constraints.meet.expression': 'sum(p / eff, over=generator) >= demand'})
        with pytest.raises(sps.errors.DataError, match='eff') as fresh:
            sps.build(spec, UPDATE_ROLE_DATA | _roles(eff=[0.0, 2.0]))
        with sps.build(spec, UPDATE_ROLE_DATA) as model, pytest.raises(sps.errors.DataError) as updated:
            model.update(_roles(eff=[0.0, 2.0]))
        assert str(updated.value) == str(fresh.value)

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


@pytest.fixture
def spliced(monkeypatch) -> list[bool]:
    """One entry per update that read new numbers onto the standing build rather than building again."""
    real = _api.spliced_model
    took: list[bool] = []
    monkeypatch.setattr(_api, 'spliced_model', lambda *args: took.append(True) or real(*args))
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
        name: pl.DataFrame({'g': ['a', 'b'], 'value': value if isinstance(value, list) else [value] * 2})
        for name, value in values.items()
    }


class TestAChangeOfNumbersAlone:
    """New numbers at the coordinates they had are read onto the standing build, and anything else builds in full."""

    @pytest.mark.parametrize(
        ('entries', 'change', 'skips', 'loads'),
        [
            pytest.param({}, {'cap': [8.0, 9.0]}, True, 1, id='a bound'),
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
            _same_tables(model._built.tables, reference._built.tables)
            assert model.solve().objective == pytest.approx(reference.solve().objective), 'a fresh build answers alike'
            assert bool(spliced) is skips, f'the update {"skipped" if spliced else "ran"} the build'
            assert model.metrics().solver_instances == loads, f'loaded {model.metrics().solver_instances} times'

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
                        'parameters.lim': {'dims': ['generator'], 'missing': 'absent'},
                        'constraints.each': {'dims': ['generator'], 'expression': 'p * lim <= cap'},
                    },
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
        spec = override(UPDATE_ROLES, **{'constraints.meet.expression': 'sum(eff * p * p, over=generator) <= demand'})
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
        change, close, closed = member._change_coefficients, member.close, []

        def stop_after_one(self, rows, cols, values):
            change(self, rows[:1], cols[:1], values[:1])
            raise KeyboardInterrupt

        def counted(self):
            closed.append(self)
            close(self)

        with sps.build(UPDATE_PER_ROW, UPDATE_ROLE_DATA) as model, sps.build(UPDATE_PER_ROW, UPDATE_ROLE_DATA) as fresh:
            model.solve(solver_name=solver_name)
            with monkeypatch.context() as patched:
                patched.setattr(member, '_change_coefficients', stop_after_one)
                patched.setattr(member, 'close', counted)
                with pytest.raises(KeyboardInterrupt):
                    model.update(_roles(eff=[2.0, 2.0])).solve(solver_name=solver_name)
            assert len(closed) == 1, 'the solver the push stopped on was closed once'
            got = model.update({'eff': UPDATE_ROLE_DATA['eff']}).solve(solver_name=solver_name).objective
            assert got == pytest.approx(fresh.solve(solver_name=solver_name).objective), 'a fresh build answers alike'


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


class TestAPortUpdatedAnswersWhatAFreshBuildAnswers:
    def test_each_number_of_a_port_updated_in_turn_writes_what_a_fresh_build_writes(
        self, port: dict[str, Any], tmp_path: Path
    ) -> None:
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
