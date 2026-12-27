"""An update that brings new numbers alone looks at those and nothing else, from the second one of its parameters on.

That the answers are a fresh build's is ``tests/test_update.py``.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve import _api
from specsolve._engine import prepared
from specsolve._sinks import SOLVERS
from specsolve._sinks.solver import Solver
from tests.helpers import named_spec

if TYPE_CHECKING:
    from collections.abc import Callable

#: `cap * avail` is the product of two parameters, `price` is the cost of `p`, and `never` has no row.
SPEC = named_spec(
    'over_g',
    {
        'parameters': {
            'cap': {'dims': ['g']},
            'avail': {'dims': ['g']},
            'price': {'dims': ['g']},
            'most': {'dims': ['g']},
            'need': {'dims': []},
            'on': {'dims': ['g'], 'dtype': 'bool'},
        },
        'variables': {'x': None, 'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 'most'}}},
        'constraints': {
            'limit': {'dims': ['g'], 'expression': 'p <= cap * avail'},
            'never': {'dims': ['g'], 'where': 'on', 'expression': 'p <= cap'},
            'meet': {'dims': [], 'expression': 'sum(p) >= need'},
        },
        'objective': {'sense': 'minimize', 'expression': 'sum(p * price)'},
    },
)
LABELS = ['a', 'b', 'c']


def _over_g(*values: float) -> pl.DataFrame:
    return pl.DataFrame({'g': LABELS, 'value': [*values]})


SOURCES = {
    'g': LABELS,
    'cap': _over_g(9.0, 9.0, 9.0),
    'avail': _over_g(1.0, 1.0, 1.0),
    'price': _over_g(1.0, 2.0, 3.0),
    'most': _over_g(9.0, 9.0, 9.0),
    'need': 6.0,
    'on': pl.DataFrame({'g': LABELS, 'value': [False] * 3}),
}


@pytest.fixture
def model(monkeypatch):
    """The model once `cap`, `avail`, `need` and `most` were updated, which refuses to look at any other source from there on."""

    def refused(*_: object) -> None:
        raise AssertionError('an update of numbers alone read the other sources')

    with sps.build(SPEC, SOURCES) as built:
        for name in ('cap', 'avail', 'need', 'most'):
            built.update({name: SOURCES[name]})
        built.solve()
        monkeypatch.setattr(_api, 'attach_sources', refused)
        yield built


class TestContract:
    class TestWhatItLooksAt:
        @pytest.mark.parametrize(
            'given',
            [
                pytest.param(lambda t: t, id='a-table'),
                pytest.param(lambda t: t.lazy(), id='a-lazy-table'),
                pytest.param(
                    lambda t: t.with_columns(note=pl.lit('x')).select('note', 'value', 'g'), id='more-columns'
                ),
                pytest.param(lambda t: t['value'].to_list(), id='a-list'),
                pytest.param(lambda t: t['value'].to_numpy(), id='an-array'),
                pytest.param(lambda t: dict(t.iter_rows()), id='a-mapping'),
                pytest.param(
                    lambda t: pytest.importorskip('pandas').DataFrame(t.to_dict(as_series=False)), id='pandas'
                ),
            ],
        )
        def test_the_values_alone_whatever_shape_they_come_in(
            self, model, given: Callable[[pl.DataFrame], Any]
        ) -> None:
            """A row of `cap` is the limit of one `p`, and the cheapest one is short of the 6 needed."""
            solved = model.update({'cap': given(_over_g(1.0, 2.0, 9.0))}).solve()
            assert solved.objective == pytest.approx(1 + 4 + 9), '1 at a price of 1, 2 at 2 and 3 at 3'

        def test_a_number(self, model) -> None:
            """`need` has no dimension, so its value is the source."""
            solved = model.update({'need': 5.0}).solve()
            assert solved.objective == pytest.approx(5.0), 'the cheapest one alone, at a price of 1'

        def test_an_answer_reads_the_values_it_was_solved_at(self, model) -> None:
            """What an answer works out when it is asked has the numbers of its own solve, not of the update after it."""
            before = model.update({'cap': _over_g(1.0, 2.0, 9.0)}).solve()
            model.update({'cap': _over_g(5.0, 5.0, 5.0)}).solve()
            assert before.evaluate('sum(cap)')['value'].to_list() == [12.0], 'the 1, 2 and 9 it was solved at'

        def test_an_archive_has_the_values_it_was_solved_at(self, model, tmp_path) -> None:
            """The sources an archive carries are the ones the model has, the last ones passed."""
            pytest.importorskip('pyarrow', reason='an archive holds parquet files')
            path = tmp_path / 'run.zip'
            model.update({'cap': _over_g(1.0, 2.0, 9.0)}).solve(archive=path)
            assert sps.read_inputs(path).sources['cap']['value'].to_list() == [1.0, 2.0, 9.0], 'what the update passed'

        def test_a_basis_reads_the_bounds_of_the_update(self, model) -> None:
            """A column whose bounds have become equal is `fixed`, and it was at its lower one of the two before."""
            solved = model.update({'most': _over_g(9.0, 9.0, 0.0)}).solve(outputs={'basis'})
            assert dict(solved.variable_basis('p').rows())['c'] == 'fixed'

        def test_the_solve_before_it_is_forgotten(self, model) -> None:
            """An update leaves no solve to explain, though the solver still has the one before."""
            assert model.update({'need': 99.0}).solve().termination_condition == 'infeasible'
            with pytest.raises(sps.errors.SpecsolveError, match='has not been solved since it was built, updated'):
                model.update({'need': 98.0}).infeasible_subsystem()

        def test_the_ranges_are_there_once_it_is_closed(self, model) -> None:
            """Nothing read the constants before the close, so it is the last moment to work out their range."""
            model.update({'cap': _over_g(1.0, 2.0, 70.0)}).close()
            ranges = {row[0]: row[1:] for row in model.diagnostics().constant_range.rows()}
            assert ranges['limit'] == (1.0, 70.0), 'the smallest and the largest `cap`, each times an `avail` of 1'

    class TestWhatASolverIsGiven:
        def test_the_numbers_that_changed_and_no_others(self, model, monkeypatch) -> None:
            """Two updates before one solve reach the solver as one push."""
            pushed, push = [], type(model._solver)._push
            monkeypatch.setattr(
                type(model._solver), '_push', lambda self, t, changed: pushed.append(changed) or push(self, t, changed)
            )
            model.update({'cap': _over_g(9.0, 8.0, 9.0)}).update({'need': 5.0}).solve()
            [changed] = pushed
            rows = {name: placement.start for name, placement in model._built.constraints.items()}
            assert sorted(changed.constants.tolist()) == sorted([rows['limit'] + 1, rows['meet']]), (
                'one row of three, and `need`'
            )
            assert not any(at.size for at in (changed.costs, changed.bounds, changed.coefficients.values)), (
                'nothing else is new'
            )

        def test_what_changed_since_its_last_solve_and_nothing_from_before(self, model, monkeypatch) -> None:
            """`limit` had new numbers two solves ago, so there is nothing in it to compare."""
            model.update({'cap': _over_g(9.0, 8.0, 9.0)}).solve()
            given, take = [], Solver.take_numbers
            monkeypatch.setattr(Solver, 'take_numbers', lambda self, new, c: given.append(new) or take(self, new, c))
            model.update({'need': 5.0}).solve()
            [[only]] = given
            assert (only.vector, only.numbers.tolist()) == ('constant', [5.0]), '`need` alone'

        def test_a_bound_past_the_solvers_infinity_is_none(self) -> None:
            """Gurobi reads 1e100 and more as no bound, so one of them in the place of another is no change."""
            pytest.importorskip('gurobipy')
            pushed, push = [], SOLVERS['gurobi']._push
            with sps.build(SPEC, SOURCES) as model, pytest.MonkeyPatch.context() as patched:
                patched.setattr(
                    SOLVERS['gurobi'],
                    '_push',
                    lambda self, t, new: pushed.append(new.bounds.size) or push(self, t, new),
                )
                model.solve(solver_name='gurobi')
                for most in (9.0, 8.0, 1e120, 1e130):
                    model.update({'most': _over_g(most, 9.0, 9.0)}).solve(solver_name='gurobi')
            assert pushed == [0, 1, 1, 0], 'the 9 it had, another number, no bound, and no bound again'

        def test_a_push_that_raises_closes_the_solver(self, model, monkeypatch) -> None:
            """It may have taken half the numbers, so the next solve loads another."""
            loaded = model._solver

            def interrupted(*_: object) -> None:
                raise KeyboardInterrupt

            with monkeypatch.context() as patched:
                patched.setattr(type(loaded), '_push', interrupted)
                with pytest.raises(KeyboardInterrupt):
                    model.update({'need': 5.0}).solve()
            assert loaded.handle is None, 'the solver the push stopped on is closed'
            assert model.solve().objective == pytest.approx(5.0), 'the cheapest one alone, at a price of 1'

        def test_zeros_that_move_in_two_constraints_at_once(self, solver_name, monkeypatch) -> None:
            """The solver has the matrix of a build at the same numbers, though no table of the model was worked out."""
            spec = named_spec(
                'over_g',
                {
                    'parameters': {'a': {'dims': ['g']}, 'b': {'dims': ['g']}},
                    'constraints': {
                        'first': {'dims': ['g'], 'expression': 'a * x <= 8'},
                        'second': {'dims': ['g'], 'expression': 'b * x <= 9'},
                    },
                    'objective': {'sense': 'maximize'},
                },
            )
            now = {'g': LABELS, 'a': _over_g(1.0, 0.0, 2.0), 'b': _over_g(0.0, 1.0, 1.0)}
            steps = [
                {'b': _over_g(3.0, 0.0, 1.0)},
                {'a': _over_g(0.0, 4.0, 2.0)},
                {'b': _over_g(0.0, 0.0, 0.0), 'a': _over_g(5.0, 4.0, 0.0)},
                {'a': _over_g(5.0, 6.0, 0.0)},
                {'b': _over_g(7.0, 8.0, 9.0)},
            ]
            with sps.build(spec, now) as model:
                for name in ('b', 'a'):
                    model.update({name: now[name]})
                model.solve(solver_name=solver_name)
                monkeypatch.setattr(prepared, 'at_new_numbers', None)
                for new in steps:
                    now = now | new
                    solved = model.update(new).solve(solver_name=solver_name)
                    with sps.build(spec, now) as fresh:
                        want = fresh.solve(solver_name=solver_name)
                        for column in fresh._built.tables.matrix.columns:
                            got = model._solver.tables.matrix[column].to_list()
                            assert got == fresh._built.tables.matrix[column].to_list(), f'{column} of the matrix'
                        starts = fresh._built.tables.row_starts.tolist()
                        assert model._solver.tables.row_starts.tolist() == starts, 'the rows start elsewhere'
                    assert solved.objective == pytest.approx(want.objective), 'what a fresh solver finds'
                assert model.metrics().solver_instances == 1, 'the solver was loaded once'
                monkeypatch.undo()

        @pytest.mark.parametrize(
            'other',
            [
                pytest.param({'solver_name': 'highs', 'solver_options': {'time_limit': 60.0}}, id='options'),
                pytest.param({'solver_name': 'gurobi'}, id='solver'),
            ],
        )
        def test_the_whole_model_for_another_solver_or_other_options(self, model, other) -> None:
            """The one that is loaded takes the numbers alone, and any other is loaded with the model."""
            if other['solver_name'] == 'gurobi':
                pytest.importorskip('gurobipy')
            solved = model.update({'need': 5.0}).solve(**other)
            assert solved.objective == pytest.approx(5.0), 'the cheapest one alone, at a price of 1'
            assert model.metrics().solver_instances == 2, 'one before the update and one for this solve'


class TestEdgeCases:
    def test_a_product_that_is_not_finite_is_built(self) -> None:
        """Each factor is finite, so only the build that follows says what the product is: here a limit that does not bind."""
        factors, large = {name: SOURCES[name] for name in ('cap', 'avail')}, _over_g(1e308, 1e308, 1e308)
        with sps.build(SPEC, SOURCES) as model:
            for new in (factors, factors, {'cap': large, 'avail': large}):
                model.update(new)
            assert model.solve().objective == pytest.approx(6.0), 'the cheapest one alone, at a price of 1'


class TestRefusals:
    @pytest.mark.parametrize(
        ('new', 'words'),
        [
            pytest.param({'cap': _over_g(1.0, np.nan, 1.0)}, 'cap', id='not-a-number'),
            pytest.param({'cap': _over_g(1.0, 2.0, 3.0).head(2)}, 'cap', id='a-row-short'),
            pytest.param({'cap': [1.0, 2.0]}, 'cap', id='a-value-short'),
        ],
    )
    def test_what_a_build_refuses_is_refused_in_its_words(self, new, words) -> None:
        """Values that may be more than new numbers go the way of a build, however often the numbers were updated."""
        with pytest.raises(sps.errors.SpecsolveError, match=words) as fresh:
            sps.build(SPEC, SOURCES | new)
        with sps.build(SPEC, SOURCES) as model:
            for _ in range(2):
                model.update({name: SOURCES[name] for name in new})
            with pytest.raises(type(fresh.value), match=re.escape(str(fresh.value))):
                model.update(new)
