"""A dimension that gains labels: where only parameters and constraints are over it, each new label's rows come off a template, and the model is a fresh build's."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import specsolve as sps
from specsolve import _api
from specsolve._engine.assembly import templated
from specsolve.errors import DataError
from tests.helpers import named_spec

if TYPE_CHECKING:
    from collections.abc import Callable

GENERATORS, BRANCHES = ['wind', 'gas'], ['dry', 'wet']

BASE: dict[str, Any] = {
    'generator': GENERATORS,
    'branch': BRANCHES,
    'invest': pl.DataFrame({'generator': GENERATORS, 'value': [3.0, 5.0]}),
    'need': pl.DataFrame({'branch': BRANCHES, 'value': [40.0, 30.0]}),
    'spare': pl.DataFrame({'generator': GENERATORS, 'value': [5.0, 10.0]}),
}


def _const(branch: str, cut: int) -> float:
    return 200.0 - 31.0 * cut + (17.0 if branch == 'dry' else 0.0)


def _slope(branch: str, cut: int, generator: str) -> float:
    return 4.0 / (cut + 1) + (0.25 if generator == 'gas' else 0.0) + (0.125 if branch == 'wet' else 0.0)


def _cuts(
    count: int,
    const: Callable[[str, int], float] = _const,
    slope: Callable[[str, int, str], float] = _slope,
    labels: list[int] | None = None,
) -> dict[str, Any]:
    """The cut tables at the first *count* cuts, or at *labels* in that order, each cut's numbers its label's."""
    cuts = list(range(count)) if labels is None else labels
    slopes = [
        (branch, f'cut {cut}', generator, slope(branch, cut, generator))
        for branch in BRANCHES
        for cut in cuts
        for generator in GENERATORS
    ]
    keys = {'branch': pl.String, 'cut': pl.String}
    return {
        'cut': pl.Series('cut', [f'cut {cut}' for cut in cuts], dtype=pl.String),
        'cut_const': pl.DataFrame(
            [(branch, f'cut {cut}', const(branch, cut)) for branch in BRANCHES for cut in cuts],
            schema=keys | {'value': pl.Float64},
            orient='row',
        ),
        'cut_slope': pl.DataFrame(slopes, schema=keys | {'generator': pl.String, 'value': pl.Float64}, orient='row'),
    }


def _per_cut(name: str, count: int, *beside: str) -> dict[str, pl.DataFrame]:
    """Parameter *name* over the first *count* cuts, and over *beside*'s labels after them where it names a dimension."""
    others = [(label, 1.0 + at) for at, label in enumerate(BASE[beside[0]])] if beside else [(None, 0.0)]
    rows = [
        (f'cut {cut}', *((label,) if beside else ()), 60.0 + 3.0 * cut + more)
        for cut in range(count)
        for label, more in others
    ]
    return {name: pl.DataFrame(rows, schema=['cut', *beside, 'value'], orient='row')}


def _rounds(count: int) -> dict[str, Any]:
    """The first *count* rounds, labelled with whole numbers, and the floor each puts under the branches' costs."""
    rounds = pl.Series('round', range(count), dtype=pl.Int64)
    return {'round': rounds, 'round_floor': pl.DataFrame({'round': rounds, 'value': [2.5 * at for at in range(count)]})}


CUTS = named_spec('update_cuts')
CUT = 'cut_const - sum(cut_slope * cap, over=generator)'

#: A second constraint over the cuts, where the cut is the first of its dimensions.
CEILING = named_spec(
    'update_cuts',
    {
        'parameters': {'limit': {'dims': ['cut', 'generator']}},
        'constraints': {'ceiling': {'dims': ['cut', 'generator'], 'expression': 'cap <= limit'}},
    },
)
#: A constraint over the cuts alone.
FLOORED = named_spec(
    'update_cuts',
    {
        'parameters': {'floor': {'dims': ['cut']}},
        'constraints': {'floored': {'dims': ['cut'], 'expression': 'sum(theta, over=branch) >= floor'}},
    },
)
#: A cut's rows read two parameters the cuts are not over, in their constant and in their coefficients.
PRICED = named_spec(
    'update_cuts',
    {
        'constraints': {
            'optimality_cut': {
                'expression': 'theta >= cut_const + need - sum(cut_slope * cap * invest, over=generator)'
            }
        }
    },
)
SHIFTED = named_spec(
    'update_cuts',
    {
        'dimensions': {'generator': {'ordered': True}},
        'constraints': {
            'optimality_cut': {
                'expression': 'theta >= cut_const - sum(cut_slope * shift(cap, along=generator, offset=1, edge=0), over=generator)'
            }
        },
    },
)
NAMED = named_spec(
    'update_cuts',
    {
        'expressions': {'priced': {'dims': ['branch', 'cut'], 'expression': 'sum(cut_slope * cap, over=generator)'}},
        'constraints': {'optimality_cut': {'expression': 'theta >= cut_const - priced'}},
    },
)
FILLED = named_spec('update_cuts', {'parameters': {'cut_slope': {'missing': 0}}})
#: A second dimension that only a parameter and a constraint are over, labelled with whole numbers.
ROUNDS = named_spec(
    'update_cuts',
    {
        'dimensions': {'round': {'dtype': 'int'}},
        'parameters': {'round_floor': {'dims': ['round']}},
        'constraints': {'floored': {'dims': ['round'], 'expression': 'sum(theta, over=branch) >= round_floor'}},
    },
)


def _builds(model: Any) -> int:
    """How many times *model* was built whole: each build laps its matrix once, and a template laps none."""
    return model.timings().filter(step='matrix').height


@pytest.fixture
def reads(monkeypatch) -> list[str]:
    """The dimension of each template read off a standing build while the test runs, in turn."""
    read: list[str] = []

    def counted(standing: Any, dimension: str, names: Any) -> Any:
        read.append(dimension)
        return templated(standing, dimension, names)

    monkeypatch.setattr(_api, 'templated', counted)
    return read


def _same_build(model: Any, spec: Any, sources: dict[str, Any], where: str) -> None:
    """*model* holds what a build of *sources* holds: every sink table, each constraint's place and coordinates, and what the build measured."""
    with sps.build(spec, sources) as fresh:
        got, want = model._built.tables, fresh._built.tables
        for name in ('cols', 'obj', 'quad', 'qmatrix', 'rows', 'sos'):
            assert_frame_equal(getattr(got, name), getattr(want, name), check_exact=True)
        assert_frame_equal(got.matrix, want.matrix, rel_tol=1e-12)
        np.testing.assert_array_equal(got.row_starts, want.row_starts, err_msg=where)
        assert (got.row_count, got.structure) == (want.row_count, want.structure), f'{where}: another structure'
        for name, placed in fresh._built.constraints.items():
            grown = model._built.constraints[name]
            assert (grown.dims, grown.start, grown.height, grown.dense) == (
                placed.dims,
                placed.start,
                placed.height,
                placed.dense,
            ), f"{where}: constraint '{name}' stands elsewhere"
            assert_frame_equal(grown.table.collect(), placed.table.collect(), check_exact=True)
        assert model._measured == fresh._measured, f'{where}: the build measured something else'


def _grown(spec: Any, base: dict[str, Any], sources_at: Callable[[int], dict[str, Any]], *counts: int) -> Any:
    """A model of *spec* built at the first of *counts* and updated to each one after it, checked against a fresh build each time."""
    model = sps.build(spec, base | sources_at(counts[0]))
    for count in counts[1:]:
        model.update(sources_at(count))
        _same_build(model, spec, base | sources_at(count), f'at {count}')
    return model


class TestContract:
    class TestALabelAddedAfterTheOthers:
        @pytest.mark.parametrize(
            ('spec', 'base', 'sources_at'),
            [
                pytest.param(CUTS, BASE, _cuts, id='the dimension last in its constraint'),
                pytest.param(
                    CEILING,
                    BASE,
                    lambda count: _cuts(count) | _per_cut('limit', count, 'generator'),
                    id='the dimension first in a second constraint',
                ),
                pytest.param(
                    FLOORED,
                    BASE,
                    lambda count: _cuts(count) | _per_cut('floor', count),
                    id='a constraint over the dimension alone',
                ),
                pytest.param(PRICED, BASE, _cuts, id='rows that read other parameters too'),
                pytest.param(SHIFTED, BASE, _cuts, id='rows with a shift along another dimension'),
                pytest.param(NAMED, BASE, _cuts, id='rows that read a named expression'),
                pytest.param(FILLED, BASE, _cuts, id='a parameter with a fill, attached whole'),
                pytest.param(ROUNDS, BASE | _cuts(2), _rounds, id='labels that are whole numbers'),
            ],
        )
        def test_its_rows_are_given_without_a_build_and_the_model_is_a_fresh_builds(
            self, spec, base, sources_at, reads
        ):
            """One label, one more, then two at once: the template is read at the first and used for the rest."""
            with _grown(spec, base, sources_at, 2, 3, 4, 6) as model:
                assert _builds(model) == 1, 'no label after the first build was built'
                assert len(reads) == 1, 'the template is read once and kept'
                assert model.timings().filter(step='template').height == 3, 'each update logs the one step'

        @pytest.mark.parametrize(
            'sources_at',
            [
                pytest.param(
                    lambda count: {
                        name: table if name == 'cut' else table[::-1] for name, table in _cuts(count).items()
                    },
                    id='its rows in another order than the model numbers them',
                ),
                pytest.param(
                    lambda count: _cuts(
                        count,
                        slope=lambda branch, cut, generator: (
                            0.0 if (cut, generator) in {(0, 'gas'), (3, 'wind')} else _slope(branch, cut, generator)
                        ),
                    ),
                    id='a coefficient at zero at the first label, and one at a later label',
                ),
                pytest.param(
                    lambda count: _cuts(count, const=lambda branch, cut: _const(branch, cut) + count),
                    id='new numbers at the labels it had',
                ),
                pytest.param(lambda count: BASE | _cuts(count), id='every other source passed again as it was'),
            ],
        )
        def test_what_arrives_beside_it_is_in_the_model_too(self, sources_at):
            with _grown(CUTS, BASE, sources_at, 2, 3, 4, 6) as model:
                assert _builds(model) == 1, 'no label after the first build was built'

        def test_its_rows_go_onto_the_loaded_solver(self):
            with sps.build(CUTS, BASE | _cuts(1)) as model:
                model.solve()
                for count in (2, 3, 4):
                    got = model.update(_cuts(count)).solve()
                    with sps.solve(CUTS, BASE | _cuts(count)) as fresh:
                        assert got.objective == pytest.approx(fresh.objective, rel=1e-9), (
                            f'{count} cuts: another optimum'
                        )
                        assert_frame_equal(got.dual('optimality_cut'), fresh.dual('optimality_cut'), abs_tol=1e-7)
                metrics = model.metrics()
                assert (_builds(model), metrics.solver_instances) == (1, 1), 'one build, on one loaded solver'

    class TestATemplateKeptBetweenUpdates:
        @pytest.mark.parametrize(
            ('name', 'read'),
            [
                pytest.param('need', 2, id='a parameter its rows read'),
                pytest.param('spare', 1, id='a parameter its rows do not read'),
            ],
        )
        def test_new_numbers_of_another_parameter_are_in_the_rows_of_the_next_label(self, name, read, reads):
            moved = {name: BASE[name].with_columns(pl.col('value') + 11.0)}
            with _grown(PRICED, BASE, _cuts, 2, 3) as model:
                model.update(moved)
                model.update(_cuts(4))
                _same_build(model, PRICED, BASE | moved | _cuts(4), 'after the new numbers')
                assert (_builds(model), len(reads)) == (1, read), 'a template is read again only where it is stale'

        def test_two_dimensions_gain_labels_in_turn(self, reads):
            with sps.build(ROUNDS, BASE | _cuts(2) | _rounds(2)) as model:
                steps = [_cuts(3), _rounds(3), _cuts(4), _rounds(5)]
                sources = BASE | _cuts(2) | _rounds(2)
                for at, step in enumerate(steps):
                    sources = sources | step
                    model.update(step)
                    _same_build(model, ROUNDS, sources, f'after step {at}')
                assert (_builds(model), len(reads)) == (1, 4), 'a template is one dimension, read at each turn'

        def test_a_build_between_two_labels_leaves_no_template_of_the_model_before_it(self, reads):
            """A third generator is a column in every cut's rows, which the template read before it does not hold."""
            wider: dict[str, Any] = {
                'generator': [*GENERATORS, 'hydro'],
                'invest': pl.DataFrame({'generator': [*GENERATORS, 'hydro'], 'value': [3.0, 5.0, 4.0]}),
                'spare': pl.DataFrame({'generator': [*GENERATORS, 'hydro'], 'value': [5.0, 10.0, 2.0]}),
            }

            def with_hydro(count: int) -> dict[str, Any]:
                cuts = _cuts(count)
                hydro = cuts['cut_const'].select(
                    'branch', 'cut', generator=pl.lit('hydro'), value=pl.col('value') / 100
                )
                return cuts | {'cut_slope': pl.concat([cuts['cut_slope'], hydro])}

            with _grown(CUTS, BASE, _cuts, 2, 3) as model:
                model.update(wider | with_hydro(3))
                model.update(with_hydro(4))
                _same_build(model, CUTS, BASE | wider | with_hydro(4), 'after the wider model gained a cut')
                assert (_builds(model), len(reads)) == (2, 2), 'the wider model is built, and read again'


#: Every number of a cut's rows scaled by a parameter the cuts are not over.
SCALED = named_spec(
    'update_cuts',
    {
        'parameters': {'scale': {'dims': []}},
        'constraints': {
            'optimality_cut': {
                'expression': 'theta >= scale * cut_const - sum(scale * cut_slope * cap, over=generator)'
            }
        },
    },
)


class TestRefusals:
    class TestANumberPastWhatAFloatHolds:
        def test_a_coefficient_is_refused_at_the_new_label_as_a_build_refuses_it(self):
            base = BASE | {'scale': 1e200}
            past = _cuts(4, slope=lambda branch, cut, generator: 1e200 if cut == 3 else _slope(branch, cut, generator))
            with pytest.raises(DataError) as built:
                sps.build(SCALED, base | past)
            model = _grown(SCALED, base, _cuts, 2, 3)
            with pytest.raises(DataError) as updated:
                model.update(past)
            assert str(updated.value) == str(built.value)
            assert 'finite' in str(updated.value)


class TestEdgeCases:
    class TestAModelNoTemplateSays:
        @pytest.mark.parametrize(
            ('patch', 'more'),
            [
                pytest.param(
                    {
                        'variables': {'slack': {'dims': ['branch', 'cut'], 'bounds': {'lower': 0}}},
                        'constraints': {'optimality_cut': {'expression': f'theta + slack >= {CUT}'}},
                    },
                    {},
                    id='a variable over the dimension',
                ),
                pytest.param(
                    {'constraints': {'optimality_cut': {'where': "branch != 'dry'"}}},
                    {},
                    id='a where on a constraint over it',
                ),
                pytest.param(
                    {
                        'dimensions': {'cut': {'ordered': True}},
                        'constraints': {
                            'optimality_cut': {
                                'expression': 'theta >= cut_const - sum(shift(cut_slope, along=cut, offset=1, edge=0) * cap, over=generator)'
                            }
                        },
                    },
                    {},
                    id='a shift along it',
                ),
                pytest.param(
                    {
                        'dimensions': {'cut': {'ordered': True}},
                        'constraints': {
                            'optimality_cut': {
                                'expression': 'theta >= sum_back(cut_const, along=cut, window=2) - sum(cut_slope * cap, over=generator)'
                            }
                        },
                    },
                    {},
                    id='a window along it',
                ),
                pytest.param(
                    {
                        'constraints': {
                            'optimality_cut': {
                                'expression': 'theta >= cut_const - sum(cap / cut_slope, over=generator)'
                            }
                        }
                    },
                    {},
                    id='a parameter over it under a divisor',
                ),
                pytest.param(
                    {
                        'expressions': {
                            'opening': {
                                'dims': ['branch', 'cut'],
                                'cases': {'first': {'when': "cut == 'cut 0'", 'expression': 'cut_const + 9'}},
                                'otherwise': 'cut_const',
                            }
                        },
                        'constraints': {
                            'optimality_cut': {'expression': 'theta >= opening - sum(cut_slope * cap, over=generator)'}
                        },
                    },
                    {},
                    id='a region that reads it',
                ),
                pytest.param(
                    {'objective': {'expression': 'sum(cap * invest) + sum(theta, over=branch) + sum(cut_const)'}},
                    {},
                    id='an objective that reads it',
                ),
                pytest.param(
                    {
                        'constraints': {
                            'adequacy': {'expression': 'sum(cap, over=generator) >= need + sum(cut_const, over=cut)'}
                        }
                    },
                    {},
                    id='another constraint that sums over it',
                ),
                pytest.param(
                    {'constraints': {'reserve': {'where': "count(cut != 'cut 9', over=cut) >= 4"}}},
                    {},
                    id='a where elsewhere that counts its labels',
                ),
                pytest.param(
                    {'mappings': {'cut': {'home': {'dim': 'branch'}}}},
                    {'cut.home': lambda count: pl.DataFrame({'cut': _cuts(count)['cut'], 'home': ['dry'] * count})},
                    id='a mapping of it',
                ),
                pytest.param(
                    {'mappings': {'generator': {'first_cut': {'dim': 'cut'}}}},
                    {
                        'generator.first_cut': lambda _: pl.DataFrame(
                            {'generator': GENERATORS, 'first_cut': ['cut 0', 'cut 1']}
                        )
                    },
                    id='a mapping onto it',
                ),
                pytest.param(
                    {'constraints': {'reserve': {'expression': 'cap * cap >= spare'}}},
                    {},
                    id='a quadratic constraint',
                ),
                pytest.param(
                    {
                        'variables': {
                            'extra': {'dims': ['branch'], 'where': "branch != 'dry'", 'bounds': {'lower': 0}}
                        },
                        'constraints': {'held': {'dims': ['branch', 'cut'], 'expression': 'extra * cut_const >= 0'}},
                    },
                    {},
                    id='a constraint over it that leaves a row out',
                ),
            ],
        )
        def test_a_spec_whose_new_label_is_more_than_rows_like_the_others_is_built(self, patch, more):
            spec = named_spec('update_cuts', patch)
            with _grown(
                spec, BASE, lambda count: _cuts(count) | {name: at(count) for name, at in more.items()}, 2, 3, 5
            ) as model:
                assert _builds(model) == 3, 'each update built the model'

        def test_a_dimension_nothing_is_over_is_built(self):
            spec = named_spec(
                'update_cuts',
                {'parameters': {'cut_const': None, 'cut_slope': None}, 'constraints': {'optimality_cut': None}},
            )
            with _grown(spec, BASE, lambda count: {'cut': _cuts(count)['cut']}, 2, 3) as model:
                assert _builds(model) == 2, 'the update built the model'

        @pytest.mark.parametrize(
            ('before', 'after'),
            [
                pytest.param(_cuts(0), _cuts(1), id='the first label of the dimension'),
                pytest.param(_cuts(2), _cuts(3, labels=[2, 0, 1]), id='a label before the others'),
                pytest.param(_cuts(2), _cuts(2, labels=[0, 2]), id='a label in place of another'),
                pytest.param(_cuts(3), _cuts(3, labels=[0, 2, 1]), id='the same labels in another order'),
                pytest.param(
                    _cuts(2),
                    _cuts(3) | {'need': pl.DataFrame({'branch': BRANCHES, 'value': [44.0, 33.0]})},
                    id='new numbers of another parameter with the label',
                ),
                pytest.param(
                    _cuts(2),
                    _cuts(3) | {'generator': GENERATORS[::-1]},
                    id='another dimension in another order with the label',
                ),
            ],
        )
        def test_sources_that_differ_in_more_than_labels_after_the_last_are_built(self, before, after):
            with sps.build(CUTS, BASE | before) as model:
                model.update(after)
                _same_build(model, CUTS, BASE | after, 'after the update')
                assert _builds(model) == 2, 'the update built the model'

        def test_a_constant_past_what_a_float_holds_is_left_to_a_build(self):
            base = BASE | {'scale': 1e200}
            past = _cuts(4, const=lambda branch, cut: 1e200 if cut == 3 else _const(branch, cut))
            with _grown(SCALED, base, _cuts, 2, 3) as model:
                model.update(past)
                _same_build(model, SCALED, base | past, 'after the update')
                assert _builds(model) == 2, 'the update built the model'

        def test_a_factor_past_what_a_float_holds_is_left_to_a_build(self):
            """`scale * scale` is infinite where `cut_slope * scale * scale` is not, and a build multiplies in the order written."""
            spec = named_spec(
                'update_cuts',
                {
                    'parameters': {'scale': {'dims': []}},
                    'constraints': {
                        'optimality_cut': {
                            'expression': 'theta >= cut_const - sum(cut_slope * scale * scale * cap, over=generator)'
                        }
                    },
                },
            )

            def small(count: int) -> dict[str, Any]:
                return _cuts(count, slope=lambda branch, cut, generator: 1e-300 * _slope(branch, cut, generator))

            with _grown(spec, BASE | {'scale': 1e200}, small, 2, 3) as model:
                assert _builds(model) == 2, 'the update built the model'

        @pytest.mark.parametrize(
            ('before', 'after'),
            [
                pytest.param(2, 3, id='at the new label'),
                pytest.param(3, 4, id='at a label the model had'),
            ],
        )
        def test_a_parameter_short_of_a_row_is_built(self, before, after):
            """The fill stands at cut 2's slope on gas in the dry branch, which the source leaves out."""

            def short(count: int) -> dict[str, Any]:
                cuts = _cuts(count)
                listed = (pl.col('branch') != 'dry') | (pl.col('cut') != 'cut 2') | (pl.col('generator') != 'gas')
                return cuts | {'cut_slope': cuts['cut_slope'].filter(listed)}

            with _grown(FILLED, BASE, short, before, after) as model:
                assert _builds(model) == 2, 'the update built the model'
