"""An update that changes more than numbers builds the entries that read the change, and hands every other one on as it stands."""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest
from mathspec import override
from polars.testing import assert_frame_equal

import specsolve as sps
from tests.helpers import named_spec, same_tables

ENTRIES = named_spec('kept_entries')


def _over(dim: str, labels: list[Any], *values: float) -> pl.DataFrame:
    return pl.DataFrame({dim: labels, 'value': list(values)})


DATA = {
    't': [0, 1, 2],
    'g': ['a', 'b'],
    'r': [1, 2],
    'g.region': pl.DataFrame({'g': ['a', 'b'], 'region': [1, 2]}),
    'on': _over('t', [0, 1, 2], 1.0, 0.0, 1.0),
    'cap': _over('g', ['a', 'b'], 9.0, 8.0),
    'load': _over('t', [0, 1, 2], 4.0, 5.0, 6.0),
    'most': _over('r', [1, 2], 7.0, 6.0),
    'few': _over('g', ['a'], 2.0),
    'share': _over('h', ['a', 'b'], 1.0, 2.0),
    'scale': pl.DataFrame({'value': [2.0]}),
}

#: Every entry whose own data, or whose variable's, is over ``t``.
OVER_T = {'p', 'meet', 'landed', 'some', 'objective'}

FOUR = {
    't': [0, 1, 2, 3],
    'on': _over('t', [0, 1, 2, 3], 1.0, 0.0, 1.0, 1.0),
    'load': _over('t', [0, 1, 2, 3], 4.0, 5.0, 6.0, 1.0),
}


def _built_again(model: sps.types.Model, sources: dict[str, Any]) -> set[str]:
    """The entries that updating *model* with *sources* logs as built."""
    logged = model.timings().height
    model.update(sources)
    rows = model.timings().slice(logged).filter(phase='build')
    entries = rows.filter(pl.col('step').is_in(['variables', 'constraints', 'sos']))['entry'].to_list()
    return {*entries, *rows.filter(step='objective')['step']}


def _is_a_fresh_build(model: sps.types.Model, spec: Any, data: dict[str, Any]) -> None:
    """*model* has the tables, the placements and the diagnostics of a build of *data*."""
    with sps.build(spec, data) as fresh:
        got, want = model._built, fresh._built
        same_tables(got.tables, want.tables)
        assert got.tables.structure.same_as(want.tables.structure), 'the structure a solver is loaded with'
        for kind in ('variables', 'constraints'):
            placed, expected = getattr(got, kind), getattr(want, kind)
            assert list(placed) == list(expected), 'the entries in the order a build places them'
            for name, placement in placed.items():
                assert (placement.start, placement.height) == (expected[name].start, expected[name].height), name
                assert_frame_equal(placement.table.collect(), expected[name].table.collect())
        assert model.metrics().nonzeros == fresh.metrics().nonzeros, 'as many coefficients'
        says, said = model.diagnostics(), fresh.diagnostics()
        for table in ('omissions', 'coefficient_range', 'bound_range', 'constant_range', 'sparse_parameters'):
            assert_frame_equal(getattr(says, table), getattr(said, table))


CHANGES = [
    pytest.param(
        {'t': [0, 1, 2], 'g': ['a', 'b'], 'g.region': DATA['g.region']}, set(), id='labels and a mapping as they were'
    ),
    pytest.param(FOUR, OVER_T, id='a label more'),
    pytest.param({'t': [0], 'on': _over('t', [0], 1.0), 'load': _over('t', [0], 4.0)}, OVER_T, id='labels fewer'),
    pytest.param({'on': _over('t', [0, 1, 2], 0.0, 1.0, 1.0)}, OVER_T, id='a where that keeps as many elsewhere'),
    pytest.param({'on': _over('t', [0, 1, 2], 1.0, 1.0, 1.0)}, OVER_T, id='a where that holds everywhere'),
    pytest.param({'on': _over('t', [0, 1, 2], 0.0, 0.0, 0.0)}, OVER_T, id='a where that holds nowhere'),
    pytest.param({'on': _over('t', [0, 1, 2], 3.0, 0.0, 5.0)}, set(), id='a where that keeps the same'),
    pytest.param({'g.region': pl.DataFrame({'g': ['a', 'b'], 'region': [2, 2]})}, {'landed', 'shared'}, id='a mapping'),
    pytest.param({'few': _over('g', ['a', 'b'], 2.0, 1.0)}, {'some'}, id='a row more of a parameter'),
    pytest.param(
        {'few': _over('g', ['b'], 1.0), 'load': _over('t', [0, 1, 2], 1.0, 2.0, 3.0)},
        {'some', 'meet'},
        id='a row more of one, and new numbers of another',
    ),
    pytest.param(
        {
            'g': ['b', 'a'],
            'g.region': DATA['g.region'],
        },
        {'p', 'meet', 'landed', 'some', 'shared', 'objective'},
        id='labels in another order',
    ),
    pytest.param(
        {
            'r': [1, 2, 3],
            'most': _over('r', [1, 2, 3], 7.0, 6.0, 5.0),
        },
        {'first', 'z', 'one', 'landed', 'shared', 'alone', 'square', 'objective'},
        id='a label more of a dimension mapped to',
    ),
]


class TestContract:
    class TestWhichEntriesAreBuiltAgain:
        @pytest.mark.parametrize(('change', 'built'), CHANGES)
        def test_an_update_builds_the_entries_that_read_the_change(self, change, built):
            """The sets are of a variable no change reaches, but are built again where the columns before it move."""
            with sps.build(ENTRIES, DATA) as model:
                again = _built_again(model, change)
                _is_a_fresh_build(model, ENTRIES, DATA | change)
            assert again - {'one'} == built - {'one'}, 'the entries that read it, and no other'

        @pytest.mark.parametrize(('change', '_built'), CHANGES)
        def test_new_numbers_after_a_change_of_coordinates_give_what_a_fresh_build_gives(self, change, _built):
            """The plans of the entries that were kept go on, each made before the change and applied after it."""
            before = {'cap': _over('g', ['a', 'b'], 3.0, 4.0), 'scale': pl.DataFrame({'value': [3.0]})}
            after = {
                'cap': _over('g', ['a', 'b'], 5.0, 0.5),
                'scale': pl.DataFrame({'value': [0.0]}),
                'share': _over('h', ['a', 'b'], 0.0, 4.0),
            }
            again = {'scale': pl.DataFrame({'value': [7.0]}), 'share': _over('h', ['a', 'b'], 6.0, 0.0)}
            with sps.build(ENTRIES, DATA) as model:
                model.update(before | {'share': _over('h', ['a', 'b'], 2.0, 3.0)}).update(change)
                for step in (after, again):
                    model.update(step)
                    _is_a_fresh_build(model, ENTRIES, DATA | change | after | step)


class TestEdgeCases:
    class TestWhatIsKept:
        def test_the_columns_of_a_kept_constraint_are_numbered_again_and_its_numbers_stay(self):
            """One more label puts two more columns of `p` before those of `z`."""

            def alone(built):
                placement = built.constraints['alone'].span
                run = slice(*built.tables.row_starts[[placement.start, placement.stop]].tolist())
                return built.tables.structure.matrix_columns[run], built.tables.numbers.coefficient[run]

            with sps.build(ENTRIES, DATA) as model:
                columns, numbers = alone(model._built)
                assert 'alone' not in _built_again(model, FOUR), 'it reads nothing that changed'
                now_columns, now_numbers = alone(model._built)
            assert now_numbers.tolist() == numbers.tolist(), 'its numbers in its own rows'
            assert (now_columns - columns).tolist() == [0, 2, 0, 2], (
                'in each row `first` stays, before `p`, and `z` moves by the two columns `p` gained'
            )

        def test_a_model_with_no_constraint_keeps_its_variables(self):
            """There is no row to join then."""
            spec = override(ENTRIES, [{'constraints': dict.fromkeys(ENTRIES.constraints)}])
            with sps.build(spec, DATA) as model:
                assert _built_again(model, FOUR) == {'p', 'one', 'objective'}, 'what `t` reaches, and the sets after it'
                _is_a_fresh_build(model, spec, DATA | FOUR)

        def test_a_kept_objective_moves_its_costs_and_its_pairs_with_the_columns(self):
            """The objective reads `z` alone, and `p` before it gains two columns."""
            spec = override(
                ENTRIES, [{'objective': {'sense': 'minimize', 'expression': 'sum(z * z) - sum(scale * z)'}}]
            )
            with sps.build(spec, DATA) as model:
                model.update({'scale': pl.DataFrame({'value': [4.0]})})
                model.update({'scale': DATA['scale']})
                assert 'objective' not in _built_again(model, FOUR), 'it reads nothing that changed'
                _is_a_fresh_build(model, spec, DATA | FOUR)
                more = {'scale': pl.DataFrame({'value': [5.0]})}
                model.update(more)
                _is_a_fresh_build(model, spec, DATA | FOUR | more)

        def test_new_numbers_of_an_objective_built_again_follow_its_new_columns(self):
            """`p` keeps as many columns at other labels, whose costs differ, so the plan made before is another one's."""
            spec = override(ENTRIES, [{'objective': {'sense': 'minimize', 'expression': 'sum(scale * load * p)'}}])
            steps = [{'scale': pl.DataFrame({'value': [v]})} for v in (4.0, 5.0)]
            moved = {'on': _over('t', [0, 1, 2], 0.0, 1.0, 1.0)}
            with sps.build(spec, DATA) as model:
                model.update(steps[0]).update(moved).update(steps[1])
                _is_a_fresh_build(model, spec, DATA | moved | steps[1])

        def test_a_solver_stays_loaded_where_what_was_built_again_has_the_same_places(self):
            """A mapping swapped and swapped back gives the loaded structure, compared with it and not with a digest."""
            spec = override(ENTRIES, [{'constraints': {'square': None}, 'sos': {'one': None}}])
            swapped = {'g.region': pl.DataFrame({'g': ['a', 'b'], 'region': [2, 1]})}
            with sps.build(spec, DATA) as model:
                first = model.solve().objective
                model.update(swapped).update({'g.region': DATA['g.region']})
                assert model.solve().objective == pytest.approx(first), 'the model it began as'
                assert model.metrics().solver_instances == 1, 'the solver was loaded once'
                model.update(swapped).solve()
                assert model.metrics().solver_instances == 2, 'another place of a coefficient loads it again'

        def test_sets_are_built_again_where_their_variable_keeps_as_many_columns(self):
            """`p` has two columns per label of `t` as before, but at another label, which is the weight in the set."""
            spec = override(ENTRIES, [{'sos': {'one': {'variable': 'p', 'along': 't', 'type': 1}}}])
            moved = {'on': _over('t', [0, 1, 2], 0.0, 1.0, 1.0)}
            with sps.build(spec, DATA) as model:
                model.update(moved)
                _is_a_fresh_build(model, spec, DATA | moved)

        def test_a_variable_between_one_that_shrinks_and_one_that_grows_as_much_moves(self):
            """The model has as many columns as before, and `p` is one further on."""
            on, off = ({'dims': ['t'], 'where': f'on {op} 0', 'bounds': {'lower': 0, 'upper': 1}} for op in ('>', '<='))
            limits = {n: {'dims': ['t'], 'expression': f'{v} <= 1'} for n, v in (('a1', 'a_on'), ('a2', 'z_off'))}
            spec = override(
                ENTRIES,
                [
                    {'variables': {'p': {'where': None}, 'a_on': on, 'z_off': off}},
                    {'constraints': {'meet': {'where': None}, **limits}},
                ],
            )
            moved = {'on': _over('t', [0, 1, 2], 1.0, 0.0, 0.0)}
            with sps.build(spec, DATA) as model:
                columns = model.metrics().columns
                assert 'p' not in _built_again(model, moved), '`p` has no `where:` here'
                assert model.metrics().columns == columns, 'as many columns as before'
                _is_a_fresh_build(model, spec, DATA | moved)

        def test_new_numbers_beside_labels_in_another_order_give_what_a_fresh_build_gives(self):
            """`cap` is over the labels that move, so its numbers are not taken in the old order."""
            change = {'g': ['b', 'a'], 'cap': _over('g', ['a', 'b'], 1.0, 2.0)}
            with sps.build(ENTRIES, DATA) as model:
                model.update({'cap': _over('g', ['a', 'b'], 3.0, 4.0)}).update(change)
                _is_a_fresh_build(model, ENTRIES, DATA | change)

        def test_new_numbers_a_condition_reads_beside_labels_of_a_variable_it_names_give_a_fresh_build(self):
            """The columns of `p` as they stand have the old labels of `g`, so the condition cannot be read on them."""
            u = {'dims': ['t', 'g'], 'where': 'p and on > 0', 'bounds': {'lower': 0, 'upper': 1}}
            spec = override(
                ENTRIES,
                [{'variables': {'u': u}, 'constraints': {'a': {'dims': ['t', 'g'], 'expression': 'u <= 1'}}}],
            )
            change = {'g': ['b', 'a'], 'on': _over('t', [0, 1, 2], 3.0, 0.0, 5.0)}
            with sps.build(spec, DATA) as model:
                model.update(change)
                _is_a_fresh_build(model, spec, DATA | change)

        def test_variables_that_build_in_another_order_are_all_built_again(self):
            """`u` builds after `z` until its `where:` holds nowhere and names no variable, so `p` and `z` change places."""
            u = {'dims': ['r', 't'], 'where': 'z and on > 0', 'bounds': {'lower': 0, 'upper': 1}}
            spec = override(
                ENTRIES,
                [{'variables': {'a_u': u}, 'constraints': {'a': {'dims': ['r', 't'], 'expression': 'a_u <= 1'}}}],
            )
            with sps.build(spec, DATA) as model:
                before = list(model._built.variables)
                model.update({'on': _over('t', [0, 1, 2], 0.0, 0.0, 0.0)})
                assert list(model._built.variables) != before, 'the variables are placed in another order'
                _is_a_fresh_build(model, spec, DATA | {'on': _over('t', [0, 1, 2], 0.0, 0.0, 0.0)})

    class TestWhatAnUpdateReadsAgain:
        def test_a_mapping_onto_a_label_that_goes_is_refused(self):
            """The mapping was not given again, but the labels it maps onto were."""
            fewer = {'r': [1], 'most': _over('r', [1], 7.0)}
            with sps.build(ENTRIES, DATA) as model, pytest.raises(sps.errors.DataError, match=r'g\.region'):
                model.update(fewer)

        def test_an_assumption_is_checked_where_it_reads_the_change(self):
            """`cap` still covers `few` after a change of `load`, and no longer once `few` grows."""
            spec = override(ENTRIES, [{'assumptions': {'covered': {'where': 'few', 'holds': 'cap >= few'}}}])
            with sps.build(spec, DATA) as model:
                model.update({'load': _over('t', [0, 1, 2], 1.0, 2.0, 3.0)})
                with pytest.raises(sps.errors.DataError, match='covered'):
                    model.update({'few': _over('g', ['a', 'b'], 2.0, 99.0)})
