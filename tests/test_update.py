"""What an update builds and loads again, and the shape a build hands the solver, which a condition narrows."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from tests.helpers import by_coordinate, named_spec
from tests.models import DISPATCH_YAML

#: The formulas `docs/howto/faster.md` names, a rewrite beside each it says is built again.
KINDS_OF_UPDATE = named_spec('kinds_of_update')
#: Entries that share no variable, so that nothing but the place of a number tells which row or column it is of.
PLACES_CHANGED = named_spec('update_places_changed')
UNITS = ['a', 'b']


def _units(**values: list[float]) -> dict[str, pl.DataFrame]:
    """Each parameter's *values* over the two units."""
    return {name: pl.DataFrame({'unit': UNITS, 'value': column}) for name, column in values.items()}


def _over(dimension: str, values: dict[int | str, float]) -> pl.DataFrame:
    """One parameter's *values* by label of *dimension*."""
    return pl.DataFrame({dimension: list(values), 'value': list(values.values())})


#: A row more at the end, the ones there were as they are.
ROW_MORE = {
    't': [0, 1, 2],
    'slope': _over('t', {0: 3.0, 1: 5.0, 2: 1.0}),
    'need': _over('t', {0: 1.0, 1: 30.0, 2: 1.0}),
}


class TestContract:
    class TestWhichUpdatesAreFast:
        """`docs/howto/faster.md` says what each kind of update builds, and which loads the solver again."""

        @pytest.mark.parametrize(
            ('change', 'does', 'loads'),
            [
                pytest.param(_units(cap=[60.0, 70.0]), {'renewed': ['product']}, 1, id='one factor of a product'),
                pytest.param(
                    _units(cap=[60.0, 70.0], avail=[0.6, 0.7]), {'renewed': ['product']}, 1, id='both of a product'
                ),
                pytest.param(_units(xbar=[3.0, 4.0]), {'renewed': ['objective']}, 1, id='a parameter times itself'),
                pytest.param(_units(per_eff=[1.5, 3.0]), {'renewed': ['inverse']}, 1, id='the inverse of a divisor'),
                pytest.param(_units(per_eff=[0.0, 3.0]), {'renewed': ['inverse']}, 1, id='a coefficient at zero'),
                pytest.param(_units(eff=[0.5, 0.8]), {'constraints': ['divided']}, 1, id='a divisor'),
                pytest.param(_units(dev=[3.0, 4.0]), {'objective': ['']}, 1, id='a power'),
                pytest.param(
                    {'cap': pl.DataFrame({'unit': ['b', 'a'], 'value': [70.0, 60.0]})},
                    {'constraints': ['product']},
                    1,
                    id='rows in another order',
                ),
                pytest.param(
                    {'cut': [1, 2, 3], 'most': pl.DataFrame({'cut': [1, 2, 3], 'value': [90.0, 80.0, 70.0]})},
                    {'constraints': ['cuts']},
                    1,
                    id='a label more',
                ),
                pytest.param(
                    {'cut': [1], 'most': pl.DataFrame({'cut': [1], 'value': [90.0]})},
                    {'constraints': ['cuts']},
                    2,
                    id='a label less',
                ),
                pytest.param(
                    _units(on=[0.0, 1.0]), {'variables': ['q'], 'objective': ['']}, 2, id='a parameter a where reads'
                ),
            ],
        )
        def test_each_kind_of_update_does_the_work_the_page_says(self, change, does, loads) -> None:
            """New numbers are written into the entries that hold them, and only what may have others of its rows, columns or terms is built."""
            sources = _units(
                cap=[50.0, 80.0], avail=[0.5, 0.9], eff=[0.4, 0.9], per_eff=[2.0, 1.0], xbar=[1.0, 2.0],
                dev=[1.0, 2.0], on=[1.0, 1.0],
            ) | {'unit': UNITS, 'cut': [1, 2], 'most': pl.DataFrame({'cut': [1, 2], 'value': [90.0, 80.0]})}  # fmt: skip
            with sps.build(KINDS_OF_UPDATE, sources) as model:
                model.solve()
                since = model.timings().height
                model.update(change)
                rows = model.timings().slice(since).filter(phase='build').select('step', 'entry').rows()
                done = {step: [entry or '' for s, entry in rows if s == step] for step, _ in rows}
                with sps.solve(KINDS_OF_UPDATE, sources | change) as fresh:
                    assert model.solve().objective == pytest.approx(fresh.objective), 'a fresh build answers alike'
                assert model.metrics().solver_instances == loads, 'only other rows or columns load the solver again'
            assert {step: done[step] for step in done if step not in ('kept', 'matrix', 'sink_tables')} == does

        def test_a_where_true_at_more_units_keeps_the_solver_loaded(self) -> None:
            """The column a condition gives back goes in before those of the unit after it, and the solver takes it all the same."""
            sources = _units(
                cap=[50.0, 80.0], avail=[0.5, 0.9], eff=[0.4, 0.9], per_eff=[2.0, 1.0], xbar=[1.0, 2.0],
                dev=[1.0, 2.0], on=[0.0, 1.0],
            ) | {'unit': UNITS, 'cut': [1, 2], 'most': pl.DataFrame({'cut': [1, 2], 'value': [90.0, 80.0]})}  # fmt: skip
            more = _units(on=[1.0, 1.0])
            with sps.build(KINDS_OF_UPDATE, sources) as model, sps.solve(KINDS_OF_UPDATE, sources | more) as fresh:
                fewer = model.solve().primal('q').height
                got = model.update(more).solve()
                assert got.primal('q').height == fewer + 1, 'the update adds a column, or the test proves nothing'
                assert got.objective == pytest.approx(fresh.objective), 'a fresh build answers alike'
                assert model.metrics().solver_instances == 1, 'the page says added columns keep the solver loaded'

        @pytest.mark.parametrize(
            ('before', 'change'),
            [
                pytest.param(
                    {},
                    {
                        't': [1, 0, 2],
                        'slope': _over('t', {1: 3.0, 0: 3.0, 2: 1.0}),
                        'need': _over('t', {1: 30.0, 0: 1.0, 2: 1.0}),
                    },
                    id='rows, where one has the coefficient the other had',
                ),
                pytest.param({}, ROW_MORE | {'g': ['q', 'p']}, id='columns of a quadratic objective'),
                pytest.param(
                    {'cost': _over('g', {'p': 1.0, 'q': 0.0})},
                    ROW_MORE | {'cost': _over('g', {'p': 0.0, 'q': 1.0})},
                    id='the square of one column for that of another',
                ),
                pytest.param(
                    {},
                    {
                        'g': ['r', 'p', 'q'],
                        'cost': _over('g', {'r': 1.0, 'p': 4.0, 'q': 0.0}),
                        'share': _over('g', {'r': 0.0, 'p': 1.0, 'q': 0.0}),
                    },
                    id='squares, by a column put in before them',
                ),
                pytest.param(
                    {'slope': _over('t', {0: 0.0, 1: 5.0}), 'need': _over('t', {0: -1.0, 1: 30.0})},
                    {
                        't': [0, 1, 2],
                        'slope': _over('t', {0: 5.0, 1: 0.0, 2: 1.0}),
                        'need': _over('t', {0: 30.0, 1: -1.0, 2: 1.0}),
                    },
                    id='the one coefficient of two rows',
                ),
                pytest.param(
                    {},
                    ROW_MORE | {'share': _over('g', {'p': 0.0, 'q': 1.0})},
                    id='the one coefficient of a row, now of another column',
                ),
            ],
        )
        def test_an_addition_beside_others_that_change_places_answers_as_a_fresh_build(self, before, change) -> None:
            """The solver has what there was in its old places, so a new number would go to the wrong one."""
            sources = {
                't': [0, 1],
                'g': ['p', 'q'],
                'k': list(range(40)),
                'slope': _over('t', {0: 3.0, 1: 5.0}),
                'need': _over('t', {0: 1.0, 1: 30.0}),
                'cost': _over('g', {'p': 1.0, 'q': 4.0}),
                'share': _over('g', {'p': 1.0, 'q': 0.0}),
            } | before
            with sps.build(PLACES_CHANGED, sources) as model:
                model.solve()
                with sps.solve(PLACES_CHANGED, sources | change) as fresh:
                    got = model.update(change).solve()
                    assert got.objective == pytest.approx(fresh.objective), 'a fresh build answers alike'
                    for name in ('a', 'v'):
                        ours, theirs = (by_coordinate(result.primal(name)) for result in (got, fresh))
                        assert ours == pytest.approx(theirs, abs=1e-5), (
                            f'and gives each column of {name} the same value'
                        )

    class TestTheShapeIsReadOffTheBuiltModel:
        def test_a_condition_that_removes_a_column_removes_it_from_the_shape(self) -> None:
            """The shape is read off the built model, so a condition that admits other coordinates changes the counts with it."""
            sources = {
                'snapshot': [0, 1, 2, 3],
                'generator': ['wind', 'solar', 'gas'],
                'p_max': pl.DataFrame({'generator': ['wind', 'solar', 'gas'], 'value': [100.0, 60.0, 0.0]}),
                'cost': pl.DataFrame({'generator': ['wind', 'solar', 'gas'], 'value': [1.0, 2.0, 50.0]}),
                'load': pl.DataFrame({'snapshot': [0, 1, 2, 3], 'value': [40.0, 80.0, 55.0, 95.0]}),
            }
            with sps.build(DISPATCH_YAML, sources) as model:
                assert model.metrics().columns == 8, 'gas has no capacity, so p is wind and solar over four snapshots'
