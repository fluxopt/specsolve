"""``sos:`` in what a sink is handed: the written section, the set table, and a model kept as sets.

The load errors and the optima a set restricts a solve to are in ``frozen/sos.yaml``.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import polars as pl
import pytest
from mathspec import to_spec

import specsolve as sps
from specsolve._names import COL
from specsolve._sinks import SOLVERS
from specsolve.errors import SpecsolveError, SpecsolveWarning
from tests.conftest import EXAMPLES_DIR, expanded, solve_written_file
from tests.models import (
    SOS_CAP,
    SOS_DATA,
    SOS_SITES,
    SOS_SIZES,
    SOS_VALUE,
    by_site_and_size,
    sos_best,
    sos_spec,
)

SOS_YAML = EXAMPLES_DIR / 'sos.yaml'


class TestWhatTheSinksDoWithIt:
    def test_the_three_regimes_have_different_optima(self):
        """A set that does not bind is satisfied by ignoring it, so the enumeration has to separate the regimes."""
        assert (sos_best(None), sos_best(2), sos_best(1)) == (39.0, 26.0, 14.0), (
            'the enumeration no longer separates the regimes'
        )

    @pytest.mark.parametrize('sos_type', [1, 2], ids=['sos1', 'sos2'])
    def test_the_written_out_solution_is_a_member_of_the_set(self, sos_type):
        """An optimum can be right while the formulation admits shapes it should not, so the pattern is checked."""
        result = sps.solve(expanded(sos_spec(sos_type)), SOS_DATA)
        taken = result.primal('take')
        for site in SOS_SITES:
            nonzero = taken.filter((pl.col('site') == site) & (pl.col('value') > 1e-9))['size'].to_list()
            assert len(nonzero) <= sos_type, f'{site} has {len(nonzero)} nonzero members in an SOS{sos_type} set'
            if sos_type == 2 and len(nonzero) == 2:
                assert nonzero[1] - nonzero[0] == 1, f'{site} took two members that are not consecutive'

    @pytest.mark.parametrize('sos_type', [1, 2], ids=['sos1', 'sos2'])
    def test_the_lp_file_carries_the_set_and_a_reader_agrees(self, sos_type, tmp_path):
        """The section, in index order, and read back by a solver that takes it."""
        path = sps.write(sos_spec(sos_type), SOS_DATA, tmp_path / 'model.lp')
        text = path.read_text()

        assert '\nsos\n' in text, 'the LP file dropped the set entirely'
        section = text.split('\nsos\n')[1].split('\nend')[0].strip().splitlines()
        assert section == [
            f's0: S{sos_type} :: x0:1 x1:2 x2:3 x3:4',
            f's1: S{sos_type} :: x4:1 x5:2 x6:3 x7:4',
        ], 'the section is not the sets in index order, weighted by declared position'

        gurobipy = pytest.importorskip('gurobipy', reason='no shipped solver but gurobi reads an SOS section')
        with gurobipy.Env(params={'OutputFlag': 0}) as env:
            read = gurobipy.read(str(path), env=env)
            read.optimize()
            assert read.ObjVal == pytest.approx(sos_best(sos_type)), 'the written file is not the model that was built'
            read.dispose()

    def test_highs_refuses_the_written_section_which_is_why_a_set_is_written_out_for_it(self, tmp_path):
        """If HiGHS grows an SOS concept this fails, and its capability descriptor should then list ``sos``."""
        path = sps.write(sos_spec(1), SOS_DATA, tmp_path / 'model.lp')
        with pytest.raises(AssertionError):
            solve_written_file(path)


#: A row that does not bind, beside the set, so the answer has rows to price.
ROW = {'constraints': {'total': {'dims': [], 'expression': 'sum(take) <= 100'}}}
WITH_A_ROW = sos_spec(2) | ROW

SET_SOLVERS = ['gurobi', 'xpress']

#: A concave curve per generator of ``examples/sos.yaml``, so the hull undercuts it and the set bears load.
CURVE_X = {'cheap': [0.0, 40.0, 100.0], 'mid': [0.0, 60.0, 120.0]}
CURVE_Y = {'cheap': [0.0, 30.0, 55.0], 'mid': [0.0, 50.0, 85.0]}
LOADS = [30.0, 95.0, 140.0, 190.0]


def _installed(solver_name: str) -> None:
    if not SOLVERS[solver_name].is_available():
        pytest.skip(f'{solver_name} is not installed here')


def _curve_sources() -> dict[str, pl.DataFrame]:
    breakpoints = [{'generator': g, 'bp': k, 'value': v} for g, values in CURVE_X.items() for k, v in enumerate(values)]
    costs = [{'generator': g, 'bp': k, 'value': v} for g, values in CURVE_Y.items() for k, v in enumerate(values)]
    return {
        'generator': pl.DataFrame({'generator': list(CURVE_X)}),
        'snapshot': pl.DataFrame({'snapshot': range(len(LOADS))}),
        'bp': pl.DataFrame({'bp': range(len(next(iter(CURVE_X.values()))))}),
        'p_max': pl.DataFrame({'generator': list(CURVE_X), 'value': [xs[-1] for xs in CURVE_X.values()]}),
        'load': pl.DataFrame({'snapshot': range(len(LOADS)), 'value': LOADS}),
        'bp_x': pl.DataFrame(breakpoints),
        'bp_y': pl.DataFrame(costs),
    }


def _interpolated(generator: str, dispatched: float) -> float:
    xs, ys = CURVE_X[generator], CURVE_Y[generator]
    for left in range(len(xs) - 1):
        if xs[left] - 1e-9 <= dispatched <= xs[left + 1] + 1e-9:
            share = (dispatched - xs[left]) / (xs[left + 1] - xs[left])
            return ys[left] + share * (ys[left + 1] - ys[left])
    raise AssertionError(f'{generator} dispatched {dispatched}, which is off its curve')


class TestWhatASetDoesToTheRestOfTheModel:
    def test_an_absent_member_leaves_the_set_and_its_neighbours_adjacent(self):
        """With size 1 absent the members are 0, 2 and 3, and a weight orders them without closing the gap."""
        raw = sos_spec(2)
        raw['variables'] = {
            'take': {'dims': ['site', 'size'], 'bounds': {'lower': 0, 'upper': 'cap'}, 'where': 'size != 1'}
        }
        with sps.build(raw, SOS_DATA) as model:
            sets = model._built.tables.sos
        assert sets['weight'].to_list() == [1, 3, 4] * 2, 'the absent member is still in the list, or the order moved'

    def test_a_set_written_out_is_integrality_and_the_dual_message_names_it(self):
        """Written out, a set is binaries the file never declared, and the ordinary message names them."""
        result = sps.solve(expanded(sos_spec(1)), SOS_DATA)
        with pytest.raises(SpecsolveError, match="mixed-integer model: 'pick_seg'"):
            result.dual('pick_pick')

    @pytest.mark.parametrize('solver_name', SET_SOLVERS)
    @pytest.mark.parametrize('rows', [pytest.param({}, id='no-rows'), pytest.param(ROW, id='one-row')])
    def test_a_set_kept_as_a_set_has_no_duals_and_the_message_names_it(
        self, solver_name: str, rows: dict[str, Any]
    ) -> None:
        """A solver that branches on the set prices nothing, though Gurobi hands back a dual vector."""
        _installed(solver_name)
        with (
            sps.solve(sos_spec(2) | rows, SOS_DATA, solver_name, outputs={'reduced_cost'}) as result,
            pytest.raises(SpecsolveError, match="mixed-integer model: 'pick' is a special-ordered set"),
        ):
            result.reduced_cost('take')

    def test_regrouping_the_members_is_a_different_model_to_a_loaded_solver(self):
        """Two builds that differ only in which sets their columns fall into have different structure digests."""
        raw = {
            'dimensions': {'site': {'dtype': 'str'}, 'size': {'dtype': 'int', 'ordered': True}},
            'parameters': {
                'worth': {'dims': ['site', 'size']},
                'live': {'dims': ['site', 'size'], 'dtype': 'bool', 'missing': False},
            },
            'variables': {'take': {'dims': ['site', 'size'], 'bounds': {'lower': 0, 'upper': 1}, 'where': 'live'}},
            'sos': {'pick': {'variable': 'take', 'along': 'size', 'type': 1}},
            'objective': {'sense': 'maximize', 'expression': 'sum(sum(take * worth, over=site), over=size)'},
        }
        worth = by_site_and_size({('north', 0): 3.0, ('north', 1): 5.0, ('south', 0): 5.0, ('south', 1): 0.0})
        together = {'north': [True, True], 'south': [False, False]}
        apart = {'north': [True, False], 'south': [True, False]}

        def live(mask: dict[str, list[bool]]) -> dict[str, Any]:
            return {
                'site': SOS_SITES,
                'size': [0, 1],
                'worth': worth,
                'live': by_site_and_size({(s, k): mask[s][k] for s in SOS_SITES for k in (0, 1)}),
            }

        with sps.build(raw, live(together)) as model:
            one_set = model._built.tables
            model.update(live(apart))
            two_sets = model._built.tables
            assert (one_set.cols.equals(two_sets.cols), one_set.column_count, one_set.row_count) == (True, 2, 0), (
                'the two builds differ in something other than their sets, so this proves nothing'
            )
            assert two_sets.structure != one_set.structure, 'the digest calls a regrouped set the same model'

    def test_a_set_that_runs_along_a_leading_dim_still_arrives_grouped(self):
        """A set along the leading dim interleaves with every other in index order, and still arrives grouped by set."""
        raw = json.loads(json.dumps(sos_spec(1)).replace('site', 'unit'))
        data = {
            'unit': SOS_SITES,
            'size': SOS_SIZES,
            'value': by_site_and_size(SOS_VALUE).rename({'site': 'unit'}),
            'cap': by_site_and_size(SOS_CAP).rename({'site': 'unit'}),
        }
        assert sps.check(raw).variables['take'].dims == ('size', 'unit'), 'the set runs along the leading dim'
        with sps.build(raw, data) as model:
            sets = model._built.tables.sos
            assert sets['set'].to_list() == [0, 0, 0, 0, 1, 1, 1, 1], 'the members of a set did not end up together'
            assert sets['weight'].to_list() == [1, 2, 3, 4] * 2, 'a set is not in weight order'
            assert sets[COL].to_list() == [0, 2, 4, 6, 1, 3, 5, 7], 'a member is not the column its coordinate got'

    @pytest.mark.parametrize('dims', [['site', 'size'], ['size', 'site']], ids=['over-last', 'over-first'])
    def test_a_condition_that_drops_nothing_places_the_sets_where_the_arithmetic_does(self, dims: list[str]):
        """A condition that drops nothing sends one model down the counted path and the arithmetic one, to one table."""
        take = {'dims': dims, 'bounds': {'lower': 0, 'upper': 'cap'}}
        raw = sos_spec(2) | {'variables': {'take': take}}
        masked = raw | {
            'parameters': raw['parameters'] | {'live': {'dims': ['site', 'size'], 'dtype': 'bool', 'missing': False}},
            'variables': {'take': take | {'where': 'live'}},
        }
        live = by_site_and_size(
            dict.fromkeys(((site, size) for site in SOS_SITES for size in SOS_SIZES), 1.0)
        ).with_columns(pl.col('value').cast(pl.Boolean))
        with sps.build(raw, SOS_DATA) as placed, sps.build(masked, SOS_DATA | {'live': live}) as counted:
            assert placed._built.tables.sos.equals(counted._built.tables.sos), (
                'the two placements disagree about which coordinate is in which set, or at which weight'
            )

    def test_a_condition_that_empties_a_set_leaves_the_numbering_dense(self):
        """A set is renumbered where a row was dropped, so emptying the first set leaves no hole in the numbers."""
        take = {'dims': ['site', 'size'], 'bounds': {'lower': 0, 'upper': 'cap'}, 'where': 'live'}
        raw = sos_spec(1) | {'variables': {'take': take}}
        raw['parameters'] = raw['parameters'] | {'live': {'dims': ['site', 'size'], 'dtype': 'bool', 'missing': False}}
        live = by_site_and_size(
            {(site, size): float(site == 'south') for site in SOS_SITES for size in SOS_SIZES}
        ).with_columns(pl.col('value').cast(pl.Boolean))
        with sps.build(raw, SOS_DATA | {'live': live}) as model:
            assert model._built.tables.sos['set'].to_list() == [0, 0, 0, 0], (
                'the emptied set left a hole, so a set number is a position rather than an index'
            )

    def test_the_example_prices_on_the_curve_and_not_on_its_hull(self):
        """Each generator's cost sits on its own curve at its dispatch, above what the hull without the set costs."""
        sources = _curve_sources()
        result = sps.solve(expanded(SOS_YAML), sources)
        assert result.is_ok

        dispatched = result.primal('p')
        cost = result.primal('op_cost')
        on_curve = 0.0
        for row, priced in zip(dispatched.iter_rows(named=True), cost.iter_rows(named=True), strict=True):
            expected = _interpolated(row['generator'], row['value'])
            assert priced['value'] == pytest.approx(expected, abs=1e-6), (
                f'{row["generator"]} at t={row["snapshot"]} is priced off its curve'
            )
            on_curve += expected

        assert result.objective == pytest.approx(on_curve, abs=1e-6)
        relaxed = sps.solve(_without_the_set(), sources)
        assert relaxed.objective < result.objective - 1e-6, 'the hull costs the same, so the set restricts nothing here'


def _without_the_set() -> dict[str, Any]:
    """``examples/sos.yaml`` written out as its weights, convexity and link rows, minus the set: the λ hull."""
    raw = to_spec(SOS_YAML).to_dict()
    raw.pop('piecewise')
    raw['variables']['lam'] = {'dims': ['snapshot', 'generator', 'bp'], 'bounds': {'lower': 0, 'upper': 1}}
    raw['constraints'] |= {
        'convexity': {'dims': ['snapshot', 'generator'], 'expression': 'sum(lam, over=bp) == 1'},
        'dispatch': {'dims': ['snapshot', 'generator'], 'expression': 'p == sum(lam * bp_x, over=bp)'},
        'cost': {'dims': ['snapshot', 'generator'], 'expression': 'op_cost == sum(lam * bp_y, over=bp)'},
    }
    return raw


class TestAModelKeptAsSetsIsMixedInteger:
    @pytest.mark.parametrize('solver_name', SET_SOLVERS)
    def test_a_model_kept_as_sets_ends_on_no_basis(self, solver_name: str) -> None:
        """Xpress counted only integer columns as mixed-integer and read its trivial basis off a set as the answer's."""
        _installed(solver_name)
        with (
            sps.solve(WITH_A_ROW, SOS_DATA, solver_name, outputs={'basis'}) as result,
            pytest.raises(SpecsolveError, match='ended on no basis'),
        ):
            result.variable_basis('take')

    @pytest.mark.parametrize('solver_name', SET_SOLVERS)
    def test_a_partial_start_on_a_model_kept_as_sets_is_a_mixed_integer_start(self, solver_name: str) -> None:
        """A set-only model is started as a mixed-integer one, so a start that leaves a column out raises no warning."""
        _installed(solver_name)
        start = {'primal': {'take': pl.DataFrame({'site': ['north'], 'size': [1], 'value': [2.0]})}}
        with warnings.catch_warnings():
            warnings.simplefilter('error', SpecsolveWarning)
            with sps.solve(WITH_A_ROW, SOS_DATA, solver_name, start=start) as result:
                assert result.objective == pytest.approx(sos_best(2)), (
                    "a start is a hint: the optimum is still the sets' own"
                )

    @pytest.mark.parametrize('solver_name', SET_SOLVERS)
    def test_a_model_kept_as_sets_starts_from_an_earlier_answer(self, solver_name: str) -> None:
        """Gurobi was started as for an LP, and warned; Xpress was started from the trivial basis it read off a set."""
        _installed(solver_name)
        with (
            sps.solve(WITH_A_ROW, SOS_DATA, solver_name, outputs={'basis'}) as earlier,
            sps.solve(WITH_A_ROW, SOS_DATA, solver_name, start=earlier) as result,
        ):
            assert result.objective == pytest.approx(sos_best(2)), 'started from its own optimum, the solve stays there'
