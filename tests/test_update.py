"""Re-solving one built model with new numbers: an update answers what a fresh build answers, on a kept solver or not.

`metrics().solver_instances` says which; the one case that is a build alone is in ``frozen/update.yaml``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import polars as pl
import pytest
import yaml
from mathspec import to_spec

import specsolve as sps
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
    UPDATE_ROLES,
    update_reach_sources,
    update_reaching,
)

if TYPE_CHECKING:
    from pathlib import Path


class Rung(NamedTuple):
    """One row of the update table: which model, what changes, what may be kept."""

    model: str
    change: dict[str, pl.DataFrame]
    keeps_the_solver: bool


def _case(rung: Rung, dispatch_yaml: Any) -> tuple[Any, dict[str, Any]]:
    """The rung's model and the sources that build it, labels included."""
    return {
        'dispatch': lambda: (dispatch_yaml, update_sources() | UPDATE_COORDINATES),
        'reach': lambda: (UPDATE_REACH, update_reach_sources()),
        'knapsack': lambda: KNAPSACK.inputs,
    }[rung.model]()


#: Each rung of the update contract (``Model.update``): the model it moves, what
#: changes, and whether the loaded solver may be kept. `p_max` appears twice: it
#: gates ``where: p_max > 0`` *and* bounds the variable, so whether it is
#: structural depends on its values.
#:
#: The `reach` rungs move the objective constant, a coefficient, a coefficient's
#: column and a coefficient's row, and each changes the answer. A coefficient at
#: 0.8 leaves `a` alone cheapest in the north: at 0.5 it would tie `b`, and a
#: warm solve and a cold one may stop at either optimum.
RUNGS = [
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


class TestAnUpdateAnswersWhatAFreshBuildAnswers:
    @pytest.mark.parametrize('rung', RUNGS)
    def test_a_update_answers_what_a_fresh_build_answers(self, dispatch_yaml, rung, solver_name):
        """The oracle, over every entry and every sink that can stay loaded: the reference build is the truth."""
        spec, given = _case(rung, dispatch_yaml)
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

    @pytest.mark.parametrize('rung', [rung for rung in RUNGS if rung.values[0].keeps_the_solver])
    def test_an_update_and_its_undoing_answer_on_one_loaded_solver(self, dispatch_yaml, rung, solver_name):
        """There and back: the second update restores the numbers the model was loaded with."""
        spec, given = _case(rung, dispatch_yaml)
        variables = list(to_spec(spec).program.variables)

        def answer(result: Any) -> tuple[float, list[list[tuple[Any, ...]]]]:
            return result.objective, [result.primal(name).rows() for name in variables]

        with sps.build(spec, given) as model:
            first = answer(model.solve(solver_name=solver_name))
            moved = answer(model.update(rung.change).solve(solver_name=solver_name))
            back = answer(model.update({name: given[name] for name in rung.change}).solve(solver_name=solver_name))

            assert moved != first, 'the rung has to move the answer, or the way back proves nothing'
            assert back == first, 'the solver kept a number the second update took back'
            assert model.metrics().solver_instances == 1, 'each update moved only numbers, so the solver stayed loaded'


#: A unit's missing capacity read by the label its kind is given: 3 for main, and 0 or nothing for spare.
BY_KIND = {
    'dimensions': {'f': {'dtype': 'str'}, 'kind': {'dtype': 'str', 'one_of': ['main', 'spare']}},
    'mappings': {'f': {'kind': {'dim': 'kind'}}},
    'parameters': {
        'cap': {'dims': ['f'], 'missing': {'by': 'f[kind]', 'fill': {'spare': 0}, 'otherwise': 3}},
        'w': {'dims': ['f']},
    },
    'variables': {'x': {'dims': ['f'], 'bounds': {'lower': 0, 'upper': 10}}},
    'constraints': {'c': {'dims': ['f'], 'expression': 'x <= cap'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x * w)'},
}

#: The same, with spare read as absent and x built only where the data gave cap a row and ``on`` holds.
BY_KIND_GIVEN = override(
    BY_KIND,
    **{
        'parameters.cap.missing': {'by': 'f[kind]', 'fill': {'spare': 'absent'}, 'otherwise': 3},
        'parameters.on': {'dims': ['f'], 'dtype': 'bool'},
        'variables.x.where': 'cap AND on',
    },
)


def _by_kind_sources(**more: pl.DataFrame) -> dict[str, Any]:
    """Every unit main, so each missing capacity reads 3, and cap given at a alone."""
    return {
        'f': ['a', 'b', 'c'],
        'kind': ['main', 'spare'],
        'f.kind': pl.DataFrame({'f': ['a', 'b', 'c'], 'kind': ['main', 'main', 'main']}),
        'cap': pl.DataFrame({'f': ['a'], 'value': [4.0]}),
        'w': pl.DataFrame({'f': ['a', 'b', 'c'], 'value': [1.0, 1.0, 1.0]}),
        **more,
    }


class TestAMissingRowReadByALabelAfterAnUpdate:
    @pytest.mark.parametrize(
        ('spec', 'given', 'change'),
        [
            pytest.param(
                BY_KIND,
                _by_kind_sources(),
                {'f.kind': pl.DataFrame({'f': ['a', 'b', 'c'], 'kind': ['main', 'spare', 'spare']})},
                id='the-mapping-it-reads-the-label-from',
            ),
            pytest.param(
                BY_KIND_GIVEN,
                _by_kind_sources(
                    **{'f.kind': pl.DataFrame({'f': ['a', 'b', 'c'], 'kind': ['main', 'spare', 'main']})},
                    on=pl.DataFrame({'f': ['a', 'b', 'c'], 'value': [True, True, True]}),
                ),
                {'on': pl.DataFrame({'f': ['a', 'b', 'c'], 'value': [True, False, True]})},
                id='another-parameter-while-it-is-kept',
            ),
        ],
    )
    def test_an_update_answers_what_a_fresh_build_answers(self, spec, given, change):
        """A missing row follows the mapping it reads a label from, and a bare name the rows the data gave, as at a build."""
        with sps.solve(spec, {**given, **change}) as reference, sps.build(spec, given) as model:
            model.solve()
            updated = model.update(change).solve()
            assert updated.objective == pytest.approx(reference.objective), 'the update reached a different optimum'


#: The option name each sink gives a time limit; `solver_options` is forwarded
#: verbatim.
LIMITS = {'highs': 'time_limit', 'gurobi': 'TimeLimit', 'xpress': 'timelimit'}


#: Two generators, each up to 10, meeting one demand: the cheapest dispatch is the demand.
FLEET = {
    'dimensions': {'generator': {'dtype': 'str'}},
    'parameters': {'cap': {'dims': ['generator']}, 'demand': {'dims': []}},
    'variables': {'p': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
    'constraints': {'meet': {'dims': [], 'expression': 'sum(p, over=generator) >= demand'}},
    'objective': {'sense': 'minimize', 'expression': 'sum(p)'},
}


def _fleet_cap() -> pl.DataFrame:
    return pl.DataFrame({'generator': ['a', 'b'], 'value': [10.0, 10.0]})


def _labels_as_an_iterator() -> dict[str, Any]:
    return {'generator': iter(['a', 'b']), 'cap': _fleet_cap()}


def _cap_as_a_record_batch_reader() -> dict[str, Any]:
    pa = pytest.importorskip('pyarrow')
    table = _fleet_cap().to_arrow()
    return {'generator': ['a', 'b'], 'cap': pa.RecordBatchReader.from_batches(table.schema, table.to_batches())}


class TestWhenTheSolverIsLoadedAgain:
    """Only an update that moves a solver index loads the solver again."""

    @pytest.mark.parametrize('rung', RUNGS)
    def test_only_a_update_that_moves_a_solver_index_loads_the_solver_again(self, dispatch_yaml, rung, solver_name):
        """The fast path is taken exactly when the structure stayed the same."""
        spec, given = _case(rung, dispatch_yaml)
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

    def test_a_solve_asking_for_other_options_loads_the_model_again(self, update_model, solver_name):
        """Options are recorded at the load, so they are part of what may be kept."""
        option = LIMITS[solver_name]
        update_model.solve(solver_name=solver_name, solver_options={option: 60.0})
        update_model.solve(solver_name=solver_name, solver_options={option: 120.0})
        assert update_model.metrics().solver_instances == 2, 'a solver told the first options cannot be told others'

        update_model.solve(solver_name=solver_name, solver_options={option: 120.0})
        assert update_model.metrics().solver_instances == 2, (
            'the same options ask for the model the solver already holds'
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

    def test_a_quadratic_constraint_whose_linear_part_changed_loads_again(self):
        """A quadratic row goes to the solver whole, so a coefficient of its linear part loads the model again."""
        pytest.importorskip('gurobipy', reason='only the gurobi sink takes a quadratic constraint')
        spec = override(
            UPDATE_ROLES, **{'constraints.meet.expression': 'sum(eff * p + p * p, over=generator) >= demand'}
        )
        changed = {'eff': UPDATE_ROLE_DATA['eff'].with_columns(pl.Series('value', [0.5, 4.0]))}
        with sps.build(spec, UPDATE_ROLE_DATA) as model, sps.build(spec, UPDATE_ROLE_DATA | changed) as reference:
            model.solve(solver_name='gurobi')
            got = model.update(changed).solve(solver_name='gurobi').objective
            assert got == pytest.approx(reference.solve(solver_name='gurobi').objective, rel=1e-6), (
                'a fresh build answers alike'
            )
            assert model.metrics().solver_instances == 2, 'a quadratic row whose linear part changed was kept'

    def test_a_coefficient_an_update_moves_below_the_highs_cut_warns(self):
        """HiGHS drops a coefficient of 5e-13 taken in place as it does on a load, and the update says so as a load does."""
        spec = {
            'parameters': {'a': {'dims': []}},
            'variables': {'x': {'dims': [], 'bounds': {'lower': 0}}},
            'constraints': {'c': {'dims': [], 'expression': 'a * x >= 0.001'}},
            'objective': {'sense': 'minimize', 'expression': 'x'},
        }
        with sps.build(spec, {'a': pl.DataFrame({'value': [1.0]})}) as model:
            model.solve().close()
            with pytest.warns(sps.errors.SpecsolveWarning, match=r'drops 1 constraint coefficient.*5e-13.*1e-12'):
                model.update({'a': pl.DataFrame({'value': [5e-13]})}).solve().close()
            assert model.metrics().solver_instances == 1, 'the coefficient went in place, not by a load'


class TestWhatAnUpdateTakesAndLeaves:
    def test_a_update_takes_a_change_at_a_time_and_keeps_the_rest(self, dispatch_yaml, update_model):
        """Partial by construction: what is not named keeps what `build` bound."""
        every = {
            **update_sources(),
            'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [1.0, 2.0, 3.0, 4.0]}),
        }
        with sps.solve(dispatch_yaml, every | UPDATE_COORDINATES) as reference:
            updated = update_model.update({'load': every['load']}).solve()
            assert updated.objective == pytest.approx(reference.objective)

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

    def test_a_dimension_s_labels_update_as_a_source(self, update_model):
        """A dimension's labels are a source (the data-attachment rules), so `update` takes them like any other."""
        change = {'snapshot': [0, 1], 'load': pl.DataFrame({'snapshot': [0, 1], 'value': [5.0, 6.0]})}
        assert update_model.update(change).solve().primal('p').height > 0, (
            "a dimension's labels are a source, and update as one"
        )

    def test_an_update_that_drops_a_label_refuses_the_unchanged_parameter_still_over_it(self, update_model):
        """`load` is not in the update, but its row at snapshot 3 names a label the dimension no longer has."""
        with pytest.raises(sps.errors.DataError, match="parameter 'load' has value"):
            update_model.update({'snapshot': [0, 1, 2]})

    @pytest.mark.parametrize(
        ('labels', 'refusal'),
        [
            pytest.param(['gas', 'wind', 'solar'], None, id='reordered'),
            pytest.param(['wind', 'gas'], "parameter 'cost' has value", id='short-of-a-label'),
        ],
    )
    def test_an_update_after_a_dimension_file_is_rewritten_answers_what_a_fresh_build_does(
        self, dispatch_yaml, tmp_path, labels, refusal
    ):
        """A dimension file rewritten in place counts as changed, where `cost` and `p_max` kept the old labels' type."""
        path = tmp_path / 'generator.parquet'
        pl.DataFrame({'generator': UPDATE_GENERATORS}).write_parquet(path)
        data = update_sources() | {'snapshot': UPDATE_SNAPSHOTS, 'generator': path}
        load = pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [41.0, 81.0, 56.0, 96.0]})
        with sps.build(dispatch_yaml, data) as model:
            pl.DataFrame({'generator': labels}).write_parquet(path)
            if refusal is not None:
                with pytest.raises(sps.errors.DataError, match=refusal):
                    model.update({'load': load})
                return
            with sps.build(dispatch_yaml, data | {'load': load}) as fresh:
                expected = fresh.solve().objective
            assert model.update({'load': load}).solve().objective == pytest.approx(expected), 'as a fresh build answers'

    def test_an_update_keeps_a_filled_parameter_with_the_coordinates_its_data_gave(self, dispatch_yaml):
        """`derate` is `missing: 1` with a row for `gas` alone, so `where: derate` caps only `gas`, after the update too."""
        spec = yaml.safe_load(dispatch_yaml.read_text())
        spec['parameters']['derate'] = {'dims': ['generator'], 'missing': 1}
        spec['constraints']['derated'] = {
            'dims': ['snapshot', 'generator'],
            'where': 'derate',
            'expression': 'p <= derate * p_max',
        }
        derate = pl.DataFrame({'generator': ['gas'], 'value': [0.5]})
        data = update_sources() | UPDATE_COORDINATES | {'derate': derate}
        load = pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [41.0, 81.0, 56.0, 96.0]})
        with sps.build(spec, data) as model:
            rows = model.metrics().rows
            model.update({'load': load})
            assert model.metrics().rows == rows, 'the same rows, derated for gas alone'
            with sps.build(spec, data | {'load': load}) as fresh:
                assert model.solve().objective == pytest.approx(fresh.solve().objective), 'as a fresh build answers'

    def test_a_update_can_grow_a_dimension(self):
        """Appending rows is an update — the Benders master, in three lines."""
        master = {
            'dimensions': {'generator': {'dtype': 'str'}, 'cut': {'dtype': 'int'}},
            'parameters': {
                'invest': {'dims': ['generator']},
                'cut_const': {'dims': ['cut']},
                'cut_slope': {'dims': ['cut', 'generator']},
            },
            'variables': {
                'cap': {'dims': ['generator'], 'bounds': {'lower': 0, 'upper': 100}},
                'theta': {'dims': [], 'bounds': {'lower': 0}},
            },
            'constraints': {
                'optimality_cut': {
                    'dims': ['cut'],
                    'expression': 'theta >= cut_const + sum(cut_slope * cap, over=generator)',
                }
            },
            'objective': {'sense': 'minimize', 'expression': 'sum(cap * invest) + theta'},
        }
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

            assert grown.objective == pytest.approx(reference.objective)
            assert grown.primal('cap').equals(reference.primal('cap'))
            assert model.metrics().solver_instances == 2, 'more rows than the solver holds is a load, not a push'

    def test_a_written_file_follows_the_update(self, update_model, tmp_path):
        """`write` reads the built model, so it reads the updated one."""
        update_model.write(tmp_path / 'before.lp')
        update_model.update({'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS, 'value': [7.0, 7.0, 7.0, 7.0]})})
        update_model.write(tmp_path / 'after.lp')

        after = (tmp_path / 'after.lp').read_text()
        assert (tmp_path / 'before.lp').read_text() != after
        assert '7' in after

    def test_a_update_that_cannot_build_leaves_nothing_half_built(self, update_model):
        """The build's own rule, one call later: a failure releases the model."""
        update_model.solve()
        with pytest.raises(sps.errors.DataError):
            update_model.update({'load': pl.DataFrame({'snapshot': [0, 0, 1], 'value': [1.0, 2.0, 3.0]})})

        with pytest.raises(sps.errors.SpecsolveError, match='no built model to hand over'):
            update_model.solve()

    def test_an_update_after_a_refused_one_reads_the_refused_source_again(self, update_model):
        """The refused `load` is still the model's source, so an update of `cost` alone is refused for it, as a fresh build is."""
        with pytest.raises(sps.errors.DataError):
            update_model.update({'load': pl.DataFrame({'snapshot': [0, 0, 1], 'value': [1.0, 2.0, 3.0]})})
        with pytest.raises(sps.errors.DataError, match='load'):
            update_model.update({'cost': pl.DataFrame({'generator': UPDATE_GENERATORS, 'value': [9.0, 2.0, 1.0]})})

    def test_new_numbers_on_a_row_the_build_dropped_are_refused_as_a_fresh_build_refuses_them(self):
        """`a` has no row at t=2, so `limit` drops that row, and a zero divisor there is still refused as a fresh build refuses it."""
        spec = {
            'dimensions': {'t': {'dtype': 'int', 'ordered': True}},
            'parameters': {'a': {'dims': ['t'], 'missing': 0}, 'cap': {'dims': ['t']}, 'eff': {'dims': ['t']}},
            'variables': {'x': {'dims': ['t'], 'bounds': {'lower': 0}}},
            'constraints': {'limit': {'dims': ['t'], 'expression': 'a * x <= cap / eff'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
        }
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

    def test_a_divisor_falling_to_zero_is_refused_as_a_fresh_build_refuses_it(self):
        """`p / eff` read again on the old indices still refuses a divisor of zero, in a fresh build's words."""
        spec = override(UPDATE_ROLES, **{'constraints.meet.expression': 'sum(p / eff, over=generator) >= demand'})
        change = {'eff': UPDATE_ROLE_DATA['eff'].with_columns(pl.Series('value', [0.0, 2.0]))}
        with pytest.raises(sps.errors.DataError, match='eff') as fresh:
            sps.build(spec, UPDATE_ROLE_DATA | change)
        with sps.build(spec, UPDATE_ROLE_DATA) as model, pytest.raises(sps.errors.DataError) as updated:
            model.update(change)
        assert str(updated.value) == str(fresh.value), 'the update refuses what a fresh build refuses, in its words'

    @pytest.mark.parametrize(
        'one_shot',
        [
            pytest.param(_labels_as_an_iterator, id='labels-iterator'),
            pytest.param(_cap_as_a_record_batch_reader, id='parameter-record-batch-reader'),
        ],
    )
    def test_an_update_keeps_a_one_shot_source_it_does_not_replace(self, one_shot):
        """An update read every source again, so a one-shot source the build had spent came back empty."""
        with sps.build(FLEET, one_shot() | {'demand': pl.DataFrame({'value': [8.0]})}) as model:
            assert model.solve().objective == pytest.approx(8.0), 'the demand, met from the generators the build read'
            updated = model.update({'demand': pl.DataFrame({'value': [9.0]})}).solve()
            assert updated.objective == pytest.approx(9.0), 'the new demand, met from the generators the build read'

    def test_diagnostics_report_the_shape_the_solver_was_handed(self, dispatch_yaml):
        """The size question `check` cannot answer, needing no data where this needs all of it."""
        with sps.build(dispatch_yaml, update_sources() | UPDATE_COORDINATES) as model:
            model.solve()
            seen = model.metrics()

            assert (seen.columns, seen.rows) == (len(UPDATE_SNAPSHOTS) * len(UPDATE_GENERATORS), len(UPDATE_SNAPSHOTS))
            assert seen.nonzeros == seen.columns, 'one balance row per snapshot, one coefficient per generator in it'
            assert model.diagnostics().omissions.is_empty(), 'every declared row reached the solver'

        assert model.metrics().nonzeros == seen.nonzeros, 'a released model still says how big it was'


def _moved(given: Any) -> Any | None:
    """*given* at the same coordinates with every number moved, or ``None`` where it holds no number to move.

    A float takes half again and an integer doubles, so a sign, and with it a
    ``where: x > 0``, stays as it was.
    """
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


def _written(model: sps.Model, path: Path) -> list[str]:
    model.write(path)
    return path.read_text().splitlines()


def _first_difference(got: list[str], expected: list[str]) -> str | None:
    """The first line where *got* and *expected* part, with both versions, or ``None`` where they are the same file."""
    for number, (a, b) in enumerate(zip(got, expected, strict=False), start=1):
        if a != b:
            return f'line {number}: {a!r}, a fresh build writes {b!r}'
    if len(got) != len(expected):
        return f'{len(got)} lines, a fresh build writes {len(expected)}'
    return None


class TestAnUpdateBuildsWhatAFreshBuildBuilds:
    def test_each_number_of_a_port_updated_in_turn_writes_what_a_fresh_build_writes(
        self, port: dict[str, Any], tmp_path: Path
    ) -> None:
        """Each numeric parameter moved in turn on one model, then all put back in one update: a fresh build's LP file each time."""
        spec = expanded(port['spec'])
        given = port_sources(port['name'])
        moves = {name: moved for name, table in sorted(given.items()) if (moved := _moved(table)) is not None}
        assert moves, f'{port["name"]} has no number to move, so it checks nothing'
        current = dict(given)
        with sps.build(spec, given) as model:
            first = _written(model, tmp_path / 'first.lp')
            for name, moved in moves.items():
                current[name] = moved
                updated = _written(model.update({name: moved}), tmp_path / 'updated.lp')
                with sps.build(spec, current) as fresh:
                    difference = _first_difference(updated, _written(fresh, tmp_path / 'fresh.lp'))
                assert difference is None, f'after updating {name!r}, {difference}'
            back = _written(model.update({name: given[name] for name in moves}), tmp_path / 'back.lp')
            assert _first_difference(back, first) is None, 'every number put back writes the file the build wrote'
