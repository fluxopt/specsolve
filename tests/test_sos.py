"""``sos:`` in what a sink is handed: the written section, the set table, and a model kept as sets.

The load errors and the optima a set restricts a solve to are in ``frozen/sos.yaml``.
"""

from __future__ import annotations

import warnings

import polars as pl
import pytest
from mathspec import to_spec

import specsolve as sps
from specsolve._sinks import SOLVERS
from specsolve.errors import SpecsolveError, SpecsolveWarning
from tests.conftest import EXAMPLES_DIR, expanded, solve_written_file
from tests.models import SOS2, SOS_DATA, SOS_SITES, sos_best, sos_spec

SOS_YAML = EXAMPLES_DIR / 'sos.yaml'
#: A concave curve per generator of ``examples/sos.yaml``, so the hull undercuts it and the set bears load.
CURVE_X = {'cheap': [0.0, 40.0, 100.0], 'mid': [0.0, 60.0, 120.0]}
CURVE_Y = {'cheap': [0.0, 30.0, 55.0], 'mid': [0.0, 50.0, 85.0]}
LOADS = [30.0, 95.0, 140.0, 190.0]


class TestWhatTheSinksAreHanded:
    @pytest.mark.parametrize('sos_type', [1, 2], ids=['sos1', 'sos2'])
    def test_a_set_written_out_or_written_to_a_file_keeps_its_members(self, sos_type, tmp_path):
        """The pattern, not only the optimum; the LP section in index order, which HiGHS refuses and Gurobi reads."""
        assert (sos_best(None), sos_best(2), sos_best(1)) == (39.0, 26.0, 14.0), 'the enumeration separates regimes'
        result = sps.solve(expanded(sos_spec(sos_type)), SOS_DATA)
        taken = result.primal('take')
        for site in SOS_SITES:
            nonzero = taken.filter((pl.col('site') == site) & (pl.col('value') > 1e-9))['size'].to_list()
            assert len(nonzero) <= sos_type, f'{site} has {len(nonzero)} nonzero members in an SOS{sos_type} set'
            if len(nonzero) == 2:
                assert nonzero[1] - nonzero[0] == 1, f'{site} took two members that are not consecutive'
        with pytest.raises(SpecsolveError, match="mixed-integer model: 'pick_seg'"):
            result.dual('pick_pick')

        path = sps.write(sos_spec(sos_type), SOS_DATA, tmp_path / 'model.lp')
        section = path.read_text().split('\nsos\n')[1].split('\nend')[0].strip().splitlines()
        assert section == [
            f's0: S{sos_type} :: x0:1 x1:2 x2:3 x3:4',
            f's1: S{sos_type} :: x4:1 x5:2 x6:3 x7:4',
        ], 'the section is the sets in index order, weighted by declared position'
        with pytest.raises(AssertionError):
            solve_written_file(path)

        gurobipy = pytest.importorskip('gurobipy', reason='no shipped solver but gurobi reads an SOS section')
        with gurobipy.Env(params={'OutputFlag': 0}) as env:
            read = gurobipy.read(str(path), env=env)
            read.optimize()
            assert read.ObjVal == pytest.approx(sos_best(sos_type)), 'the written file is not the model that was built'
            read.dispose()

    def test_the_example_prices_on_the_curve_and_not_on_its_hull(self):
        """Each generator's cost sits on its own curve at its dispatch, above what the hull without the set costs."""
        sources = {
            'generator': pl.DataFrame({'generator': list(CURVE_X)}),
            'snapshot': pl.DataFrame({'snapshot': range(len(LOADS))}),
            'bp': pl.DataFrame({'bp': range(3)}),
            'p_max': pl.DataFrame({'generator': list(CURVE_X), 'value': [xs[-1] for xs in CURVE_X.values()]}),
            'load': pl.DataFrame({'snapshot': range(len(LOADS)), 'value': LOADS}),
            'bp_x': pl.DataFrame(
                [{'generator': g, 'bp': k, 'value': v} for g, xs in CURVE_X.items() for k, v in enumerate(xs)]
            ),
            'bp_y': pl.DataFrame(
                [{'generator': g, 'bp': k, 'value': v} for g, ys in CURVE_Y.items() for k, v in enumerate(ys)]
            ),
        }
        result = sps.solve(expanded(SOS_YAML), sources)
        on_curve = 0.0
        for row, priced in zip(
            result.primal('p').iter_rows(named=True), result.primal('op_cost').iter_rows(named=True), strict=True
        ):
            expected = _interpolated(row['generator'], row['value'])
            assert priced['value'] == pytest.approx(expected, abs=1e-6), (
                f'{row["generator"]} at t={row["snapshot"]} is off its curve'
            )
            on_curve += expected
        assert result.objective == pytest.approx(on_curve, abs=1e-6), 'priced on the curve, not on its hull'

        hull = to_spec(SOS_YAML).to_dict()
        hull.pop('piecewise')
        hull['variables']['lam'] = {'dims': ['snapshot', 'generator', 'bp'], 'bounds': {'lower': 0, 'upper': 1}}
        hull['constraints'] |= {
            'convexity': {'dims': ['snapshot', 'generator'], 'expression': 'sum(lam, over=bp) == 1'},
            'dispatch': {'dims': ['snapshot', 'generator'], 'expression': 'p == sum(lam * bp_x, over=bp)'},
            'cost': {'dims': ['snapshot', 'generator'], 'expression': 'op_cost == sum(lam * bp_y, over=bp)'},
        }
        assert sps.solve(hull, sources).objective < result.objective - 1e-6, 'the hull is cheaper, so the set restricts'


def _interpolated(generator: str, dispatched: float) -> float:
    xs, ys = CURVE_X[generator], CURVE_Y[generator]
    for left in range(len(xs) - 1):
        if xs[left] - 1e-9 <= dispatched <= xs[left + 1] + 1e-9:
            share = (dispatched - xs[left]) / (xs[left + 1] - xs[left])
            return ys[left] + share * (ys[left + 1] - ys[left])
    raise AssertionError(f'{generator} dispatched {dispatched}, which is off its curve')


class TestAModelKeptAsSetsIsMixedInteger:
    @pytest.mark.parametrize('solver_name', ['gurobi', 'xpress'])
    def test_a_model_kept_as_sets_prices_nothing_ends_on_no_basis_and_starts_as_a_mip(self, solver_name: str) -> None:
        """Gurobi hands back a dual vector and was started as for an LP; Xpress read its trivial basis off a set."""
        if not SOLVERS[solver_name].is_available():
            pytest.skip(f'{solver_name} is not installed here')
        with (
            sps.solve(sos_spec(2), SOS_DATA, solver_name, outputs={'reduced_cost'}) as result,
            pytest.raises(SpecsolveError, match="mixed-integer model: 'pick' is a special-ordered set"),
        ):
            result.reduced_cost('take')
        with sps.solve(SOS2.spec, SOS_DATA, solver_name, outputs={'basis', 'reduced_cost'}) as earlier:
            with pytest.raises(SpecsolveError, match="mixed-integer model: 'pick' is a special-ordered set"):
                earlier.reduced_cost('take')
            with pytest.raises(SpecsolveError, match='ended on no basis'):
                earlier.variable_basis('take')
            with warnings.catch_warnings():
                warnings.simplefilter('error', SpecsolveWarning)
                partial = {'primal': {'take': pl.DataFrame({'site': ['north'], 'size': [1], 'value': [2.0]})}}
                for start in (partial, earlier):
                    with sps.solve(SOS2.spec, SOS_DATA, solver_name, start=start) as result:
                        assert result.objective == pytest.approx(sos_best(2)), (
                            "a start is a hint, the optimum the sets'"
                        )
