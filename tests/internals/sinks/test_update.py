"""What an update does that no answer shows: what it reads and hands over, and how long an old solver and an old build live.

That the answers are a fresh build's is ``tests/test_update.py``.
"""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve import _api, _encoding, _sources
from specsolve._sinks import SOLVERS
from tests.helpers import SIMPLEX_ITERATIONS, named_spec
from tests.models import DISPATCH_YAML, MASKED, UPDATE_COORDINATES, UPDATE_GENERATORS, UPDATE_SNAPSHOTS, update_sources

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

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

#: One column per `g`, which every row over `t` may have a coefficient for.
SHARED_COLUMNS = named_spec(
    'over_g_t',
    {
        'parameters': {'share': {'dims': ['t', 'g']}, 'price': {'dims': ['g']}, 'least': {'dims': ['t']}},
        'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}}},
        'constraints': {'served': {'dims': ['t'], 'expression': 'sum(share * x, over=g) >= least'}},
        'objective': {'sense': 'minimize', 'expression': 'sum(x * price)'},
    },
)

#: One row per label, whose coefficient is `least`.
AT_LEAST = named_spec(
    'over_g',
    {
        'parameters': {'least': {'dims': ['g']}},
        'constraints': {'atleast': {'dims': ['g'], 'expression': 'least * x >= 1'}},
    },
)

#: The name each solver gives a time limit.
LIMITS = {'highs': 'time_limit', 'gurobi': 'TimeLimit', 'xpress': 'timelimit'}


@pytest.fixture
def dispatch() -> Iterator[sps.types.Model]:
    """The example dispatch on its own data, built and open for the test's duration."""
    with sps.build(DISPATCH_YAML, update_sources() | UPDATE_COORDINATES) as model:
        yield model


def _load(*values: float) -> dict[str, pl.DataFrame]:
    return {'load': pl.DataFrame({'snapshot': UPDATE_SNAPSHOTS[: len(values)], 'value': list(values)})}


def _held(model: Any) -> np.ndarray:
    """The coefficients HiGHS holds, in ascending order."""
    return np.sort(np.asarray(model._solver.handle.getLp().a_matrix_.value_))


class TestContract:
    class TestWhatAnUpdateReadsAgain:
        @pytest.mark.parametrize(
            ('change', 'checked'),
            [
                pytest.param(_load(41.0, 81.0, 56.0, 96.0), set(), id='a parameter alone'),
                pytest.param({'snapshot': UPDATE_SNAPSHOTS}, set(), id='the labels a dimension has'),
                pytest.param(
                    {'snapshot': UPDATE_SNAPSHOTS[:3]} | _load(41.0, 81.0, 56.0),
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
        def test_a_parameter_the_update_cannot_change_is_not_checked_again(
            self, dispatch, monkeypatch, change, checked, held, check
        ):
            """Nor is one that lists the coordinates it had."""
            real, seen = getattr(held, check), set()
            monkeypatch.setattr(held, check, lambda name, *args, **kw: seen.add(name) or real(name, *args, **kw))
            dispatch.update(change)
            assert seen == checked, f'the update checked {sorted(seen)} again'

        @pytest.mark.parametrize(
            'given',
            [
                pytest.param(lambda t: t, id='a-table'),
                pytest.param(lambda t: t.lazy(), id='a-lazy-table'),
                pytest.param(
                    lambda t: t.with_columns(note=pl.lit('x')).select('note', 'value', 'snapshot'), id='more-columns'
                ),
                pytest.param(lambda t: t['value'].to_list(), id='a-list'),
                pytest.param(lambda t: t['value'].to_numpy(), id='an-array'),
                pytest.param(lambda t: dict(t.iter_rows()), id='a-mapping'),
                pytest.param(
                    lambda t: pytest.importorskip('pandas').DataFrame(t.to_dict(as_series=False)), id='pandas'
                ),
            ],
        )
        def test_new_values_are_taken_unchecked_in_every_shape(
            self, dispatch, monkeypatch, given: Callable[[pl.DataFrame], Any]
        ) -> None:
            """A parameter at the coordinates it had needs no check again, whatever shape its values come in."""

            def refused(name: str, *_: object) -> None:
                raise AssertionError(f'the update checked {name} again')

            monkeypatch.setattr(_sources, 'checked_parameter', refused)
            monkeypatch.setattr(_encoding, '_refuse_unknown_or_repeated_coordinates', refused)
            solved = dispatch.update({'load': given(_load(10.0, 20.0, 30.0, 40.0)['load'])}).solve()
            assert solved.objective == pytest.approx(100.0), 'wind serves all of the new load at a cost of 1'

    class TestHowLongASolverAndABuildLive:
        def test_a_solve_with_other_options_loads_the_model_again(self, dispatch, solver_name):
            """Options are recorded at the load, so they are part of what may be kept."""
            for limit, instances in ((60.0, 1), (120.0, 2), (120.0, 2)):
                dispatch.solve(solver_name=solver_name, solver_options={LIMITS[solver_name]: limit})
                assert dispatch.metrics().solver_instances == instances, 'loaded once for each set of options'

        @pytest.mark.parametrize(
            'then',
            [
                pytest.param(lambda model: model.update(_load(10.0, 20.0, 30.0, 40.0)).solve(), id='pushed'),
                pytest.param(lambda model: model.update(_load(9.0, 9.0) | {'snapshot': [0, 1]}).solve(), id='loaded'),
                pytest.param(lambda model: model.update(_load(10.0, 20.0, 30.0, 40.0)).close(), id='closed'),
            ],
        )
        def test_nothing_holds_the_build_before(self, dispatch, then: Callable[[Any], object]):
            """The solver holds the tables it was handed last, and lets go of the ones before (#1608)."""
            dispatch.solve()
            released = weakref.ref(dispatch._built.tables.rows)
            then(dispatch)
            gc.collect()
            assert released() is None, 'the rows of the build before are still reachable'

        def test_a_push_that_raises_part_way_closes_and_drops_the_solver(self, monkeypatch, solver_name):
            """A solver whose push raised holds a stale copy, so the change undone is not pushed onto it."""
            member = SOLVERS[solver_name]
            push, close, closed = member._push, member.close, []

            def stop_after_one(self, tables, moved):
                push(self, tables, replace(moved, coefficients=moved.coefficients[:1]))
                raise KeyboardInterrupt

            with sps.build(DISPATCH_WITH_LOSSES, LOSSES) as model:
                want = model.solve(solver_name=solver_name).objective
                with monkeypatch.context() as patched:
                    patched.setattr(member, '_push', stop_after_one)
                    patched.setattr(member, 'close', lambda self: closed.append(self) or close(self))
                    with pytest.raises(KeyboardInterrupt):
                        halved = LOSSES['eff'].with_columns(pl.col('value') / 2)
                        model.update({'eff': halved}).solve(solver_name=solver_name)
                assert len(closed) == 1, 'the solver the push stopped on was closed once'
                got = model.update({'eff': LOSSES['eff']}).solve(solver_name=solver_name)
                assert got.objective == pytest.approx(want), 'a new solver was loaded'


class TestEdgeCases:
    class TestAnUpdateThatIsInterrupted:
        def test_the_next_one_reads_every_source_again(self, dispatch, monkeypatch):
            """An update stopped after its `load` joined the sources leaves no build to keep from, so the next reads it."""
            load, cost = _load(10.0, 20.0, 30.0, 40.0), {'generator': UPDATE_GENERATORS, 'value': [1.0, 2.0, 60.0]}

            def interrupted(*_):
                raise KeyboardInterrupt

            with monkeypatch.context() as patched:
                patched.setattr(_api, '_unchanged', interrupted)
                with pytest.raises(KeyboardInterrupt):
                    dispatch.update(load)
            got = dispatch.update({'cost': pl.DataFrame(cost)}).solve().objective
            assert got == pytest.approx(100.0), 'wind serves the load given last, not the one that was built'

    class TestWhatALoadedSolverIsHanded:
        def test_every_coefficient_changed_keeps_the_basis(self, solver_name):
            """A solver handed every coefficient at once starts from the basis it had, which stays optimal here."""
            with sps.build(DISPATCH_WITH_LOSSES, LOSSES) as model:
                model.solve(solver_name=solver_name)
                model.update({'eff': LOSSES['eff'].with_columns(pl.col('value') * 1.01)}).solve(solver_name=solver_name)
                assert SIMPLEX_ITERATIONS[solver_name](model._solver) == 0, 'the basis it had is still the optimal one'
                assert model.metrics().solver_instances == 1, 'the solver kept its load'

        @pytest.mark.parametrize('zeros', [{3}, {0, 3, 4, 8}], ids=['one of 30', 'many of 30'])
        def test_a_coefficient_that_becomes_zero_and_back_keeps_the_basis(self, solver_name, zeros):
            """As the availability of a solar plant does, in the evening and in the morning; each step loads the solver again."""
            night = pl.when((pl.col('g') == 'a') & pl.col('t').is_in(zeros)).then(0.0).otherwise(pl.col('value'))
            steps = [LOSSES['eff'].with_columns(value=night), LOSSES['eff'].with_columns(pl.col('value') * 1.01)]
            iterations, from_nothing = [], []
            with sps.build(DISPATCH_WITH_LOSSES, LOSSES) as model:
                model.solve(solver_name=solver_name)
                for eff in [*steps, *steps]:
                    model.update({'eff': eff}).solve(solver_name=solver_name)
                    iterations.append(SIMPLEX_ITERATIONS[solver_name](model._solver))
                    with sps.build(DISPATCH_WITH_LOSSES, LOSSES | {'eff': eff}) as fresh:
                        fresh.solve(solver_name=solver_name)
                        from_nothing.append(SIMPLEX_ITERATIONS[solver_name](fresh._solver))
                assert model.metrics().solver_instances == 5, 'the zeros of each step are at other places'
            assert sum(iterations) < sum(from_nothing) / 2, 'each solve starts from the basis of the one before'

        @pytest.mark.parametrize('others', [0.0, 1.0], ids=['alone', 'beside-all-the-others'])
        def test_a_coefficient_that_moves_in_its_last_bits_reaches_highs(self, others):
            """The solver holds the coefficients of the tables it was last given, however few or many changed."""
            labels = [f'g{i}' for i in range(40)]

            def least(step: int) -> dict[str, object]:
                numbers = [1 + step * 1e-13, *[2.0 + step * others] * 39]
                return {'least': pl.DataFrame({'g': labels, 'value': numbers})}

            with sps.build(AT_LEAST, {'g': labels} | least(0)) as model:
                model.solve()
                for step in (1, 2):
                    model.update(least(step)).solve()
                    assert _held(model)[0] == 1 + step * 1e-13, 'to the last bit'
                assert model.metrics().solver_instances == 1, 'the solver kept its load'

        def test_a_coefficient_reaches_highs_as_given_down_to_its_cut_and_one_below_it_warns(self):
            """HiGHS holds a coefficient below its own default cut."""

            def least(value: float) -> dict[str, object]:
                return {'least': pl.DataFrame({'g': ['a'], 'value': [value]})}

            spec = override(AT_LEAST, [{'constraints': {'atleast': {'expression': 'least * x >= 0.001'}}}])
            with sps.build(spec, {'g': ['a']} | least(5e-10)) as model:
                model.solve()
                assert _held(model).tolist() == [5e-10], 'held below the default of 1e-9'
                for value in (1.0, 1.0 + 1e-9):
                    model.update(least(value)).solve()
                assert _held(model).tolist() == [1.0 + 1e-9], 'a 1e-9 change reached HiGHS'
                with pytest.warns(sps.errors.SpecsolveWarning, match=r'drops 1 constraint coefficient.*5e-13.*1e-12'):
                    model.update(least(5e-13)).solve()
                assert model.metrics().solver_instances == 1, 'each coefficient went in place, not by a load'

        @pytest.mark.parametrize(
            'edited',
            [
                pytest.param({'variables': {'p': {'domain': 'integer'}}}, id='a variable type'),
                pytest.param(
                    {'constraints': {'meet': {'expression': 'sum(eff * p, over=g) == need'}}}, id='a comparison'
                ),
                pytest.param({'objective': {'sense': 'maximize'}}, id='the sense'),
                pytest.param('column_count', id='the column count'),
                pytest.param('row_count', id='the row count'),
            ],
        )
        def test_a_model_of_another_structure_is_never_pushed(self, edited):
            """No update changes these, and a solver asked whether it keeps its load compares them all the same."""

            def tables(spec: Any) -> Any:
                with sps.build(spec, MASKED.sources) as model:
                    return model._built.tables

            built = tables(MASKED.spec)
            if isinstance(edited, str):
                other = replace(built, **{edited: getattr(built, edited) + 1})
            else:
                other = tables(override(MASKED.spec, [edited]))
            assert not other.same_structure(built), 'a model a solve may not be pushed onto was taken for the same'

        @pytest.mark.parametrize(
            ('before', 'after'),
            [
                pytest.param([1, 0, 1, 1], [0, 1, 1, 1], id='to-another-column-of-the-row'),
                pytest.param([1, 1, 0, 0], [1, 0, 0, 1], id='to-another-row-at-the-same-columns'),
            ],
        )
        def test_a_zero_that_moves_loads_the_solver_again(self, solver_name, before, after):
            """The model has as many coefficients as before, so their places alone say so."""

            def share(values: list[int]) -> dict[str, object]:
                return {'share': pl.DataFrame({'t': [0, 0, 1, 1], 'g': ['a', 'b'] * 2, 'value': values})}

            sources = {'t': [0, 1], 'g': ['a', 'b'], 'least': {0: 4.0, 1: 0.0}, 'price': {'a': 1.0, 'b': 2.0}}
            with (
                sps.build(SHARED_COLUMNS, sources | share(before)) as model,
                sps.build(SHARED_COLUMNS, sources | share(after)) as fresh,
            ):
                model.solve(solver_name=solver_name)
                got = model.update(share(after)).solve(solver_name=solver_name).objective
                assert model.metrics().solver_instances == 2, 'a zero at another place is another structure'
                assert got == pytest.approx(fresh.solve(solver_name=solver_name).objective), 'to the last bits'
