"""What an update computes, builds and loads again, and the shape a build hands the solver."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from tests.models import DISPATCH_YAML, named_spec

#: The formulas `docs/howto/faster.md` gives as examples of the kinds of update, and its two rewrites.
KINDS_OF_UPDATE = named_spec('kinds_of_update')
UNITS = ['a', 'b']


def _units(**values: list[float]) -> dict[str, pl.DataFrame]:
    """Each parameter's *values* over the two units."""
    return {name: pl.DataFrame({'unit': UNITS, 'value': column}) for name, column in values.items()}


class TestContract:
    class TestWhichUpdatesAreFast:
        """`docs/howto/faster.md` says which updates build and which load the solver again."""

        @pytest.mark.parametrize(
            ('updates', 'step', 'loads'),
            [
                pytest.param([_units(cap=[60.0, 70.0])], 'linear_update', 1, id='one factor of a product'),
                pytest.param([_units(avail=[0.6, 0.7])], 'linear_update', 1, id='the other factor of a product'),
                pytest.param(
                    [_units(cap=[60.0, 70.0]), _units(avail=[0.6, 0.7])],
                    'linear_update',
                    1,
                    id='both factors of a product in turn',
                ),
                pytest.param([_units(per_eff=[1.5, 3.0])], 'linear_update', 1, id='the inverse of a divisor'),
                pytest.param([_units(limit=[36.0, 49.0])], 'linear_update', 1, id='a product as one parameter'),
                pytest.param(
                    [_units(limit=[36.0, 49.0], per_eff=[1.5, 3.0], cap=[60.0, 70.0])],
                    'linear_update',
                    1,
                    id='three parameters in different terms',
                ),
                pytest.param(
                    [{'cap': pl.DataFrame({'unit': ['b', 'a'], 'value': [70, 60]})}],
                    'linear_update',
                    1,
                    id='whole numbers in another row order',
                ),
                pytest.param(
                    [_units(fee=[3.0, 5.0], days=[2.0, 4.0])],
                    'linear_update',
                    1,
                    id='two parameters multiplied together, and one by itself, in objective terms with no variable',
                ),
                pytest.param(
                    [_units(cap=[60.0, 70.0], avail=[0.6, 0.7])], 'sink_tables', 1, id='both factors of a product'
                ),
                pytest.param([_units(eff=[0.5, 0.8])], 'sink_tables', 1, id='a divisor'),
                pytest.param([_units(on=[0.0, 1.0])], 'sink_tables', 2, id='a parameter a where reads'),
                pytest.param([_units(floor=[0.5, 1.5])], 'sink_tables', 1, id='a parameter an assumption reads'),
            ],
        )
        def test_each_kind_of_update_does_the_work_the_page_says(self, updates, step, loads) -> None:
            """A linear update computes its numbers with no build, any other builds, and only other rows or columns load the solver again."""
            sources = {'unit': UNITS} | _units(
                cap=[50.0, 80.0], avail=[0.5, 0.9], limit=[30.0, 60.0], eff=[0.4, 0.9], per_eff=[2.0, 1.0],
                on=[1.0, 1.0], floor=[1.0, 2.0], fee=[1.0, 2.0], days=[7.0, 8.0],
            )  # fmt: skip
            with sps.build(KINDS_OF_UPDATE, sources) as model:
                model.solve()
                built = model.timings().height
                for update in updates:
                    model.update(update)
                    sources |= update
                steps = model.timings().slice(built).filter(phase='build').get_column('step').to_list()
                with sps.solve(KINDS_OF_UPDATE, sources) as fresh:
                    assert model.solve().objective == pytest.approx(fresh.objective, rel=1e-9), (
                        'as a fresh build answers'
                    )
                assert model.metrics().solver_instances == loads, 'only other rows or columns load the solver again'
            if step == 'linear_update':
                assert steps == ['linear_update'] * len(updates), 'a linear update builds nothing'
            else:
                assert step in steps, 'any other update builds the model'
                assert 'linear_update' not in steps, 'an update that builds computes nothing first'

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
