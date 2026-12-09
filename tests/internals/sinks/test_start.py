"""``start=``: an LP starts from an earlier answer's basis and a mixed-integer model from values, by coordinate, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest

import specsolve as sps
from specsolve._engine.readback import _counted
from specsolve._sinks.solver import AT_LOWER, AT_UPPER, BASIC, BASIS_STATUSES, FIXED, SUPERBASIC, seated
from specsolve._sinks.tables import SENSE_CODES
from specsolve.errors import SpecsolveError, SpecsolveWarning
from tests.fixtures import DISPATCH_SPEC
from tests.models import (
    BUSY_DISPATCH,
    BUSY_DISPATCH_CAPPED,
    BUSY_GENERATORS,
    KNAPSACK,
    SIMPLEX_ITERATIONS,
    START_BASIS_ONLY,
    START_BY_DRAW,
    START_DRAWS,
    START_TWO_ITEMS,
    WINDOW,
    WINDOW_AXIS,
    scenario_sources,
    span_sources,
    start_snapshots,
)

if TYPE_CHECKING:
    from pathlib import Path

    from specsolve.types import Result


def solved(spec: dict, given: dict, solver_name: str, **solve: Any) -> tuple[Result, int]:
    """One solve of *spec* on a fresh model, and the simplex iterations it took."""
    with sps.build(spec, given) as model:
        answer = model.solve(solver_name=solver_name, **solve)
        return answer, SIMPLEX_ITERATIONS[solver_name](model._solver)


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------


def _as_tables(answer: Result, reader: str) -> dict[str, pl.DataFrame]:
    """Every table *reader* returns off *answer*, a status as plain text: a start as one written elsewhere would be."""
    names = BUSY_DISPATCH.spec['constraints'] if reader == 'constraint_basis' else BUSY_DISPATCH.spec['variables']
    return {name: getattr(answer, reader)(name).with_columns(pl.col('value').cast(pl.String)) for name in names}


class TestAnLpStartsFromABasis:
    def test_an_unchanged_model_started_from_its_own_answer_does_no_simplex_work(self, solver_name: str) -> None:
        before, cold = solved(BUSY_DISPATCH.spec, start_snapshots(40), solver_name, outputs=START_BASIS_ONLY)
        after, warm = solved(BUSY_DISPATCH.spec, start_snapshots(40), solver_name, start=before)
        assert cold > 0, 'the model must make the simplex work, or warmth would be unobservable'
        assert warm == 0, 'the basis an optimum ended on starts the same model at that optimum'
        assert after.objective == pytest.approx(before.objective), 'a start moves the route, never the optimum'

    @pytest.mark.parametrize(
        'now',
        [pytest.param(44, id='snapshots-gained'), pytest.param(36, id='snapshots-lost')],
    )
    def test_a_model_that_gained_or_lost_coordinates_starts_from_the_ones_it_shares(
        self, solver_name: str, now: int
    ) -> None:
        """Each coordinate both builds hold keeps its status; a column gained starts at a bound, a row gained basic."""
        before, _ = solved(BUSY_DISPATCH.spec, start_snapshots(40), solver_name, outputs=START_BASIS_ONLY)
        cold_answer, cold = solved(BUSY_DISPATCH.spec, start_snapshots(now), solver_name)
        warm_answer, warm = solved(BUSY_DISPATCH.spec, start_snapshots(now), solver_name, start=before)
        assert warm < cold, 'the shared coordinates carry the work done on them'
        assert warm_answer.objective == pytest.approx(cold_answer.objective), (
            'a start moves the route, never the optimum'
        )

    def test_a_constraint_gained_enters_without_moving_the_optimum(self, solver_name: str) -> None:
        """A cutting-plane master re-solved after gaining a cut: the case #382 left open."""
        before, _ = solved(BUSY_DISPATCH.spec, start_snapshots(40), solver_name, outputs=START_BASIS_ONLY)
        capped = start_snapshots(40) | {
            'cap': pl.DataFrame({'generator': BUSY_GENERATORS, 'value': [1500.0] * len(BUSY_GENERATORS)})
        }
        cold_answer, cold = solved(BUSY_DISPATCH_CAPPED.spec, capped, solver_name)
        warm_answer, warm = solved(BUSY_DISPATCH_CAPPED.spec, capped, solver_name, start=before)
        assert warm < cold, 'the rows the cut leaves alone carry their statuses'
        assert warm_answer.objective == pytest.approx(cold_answer.objective), (
            'the cut binds the same way however it starts'
        )

    def test_one_solvers_basis_starts_another(self, solver_name: str) -> None:
        """The statuses cross in one vocabulary, so the solver that read them need not be the one that takes them."""
        before, _ = solved(BUSY_DISPATCH.spec, start_snapshots(40), 'highs', outputs=START_BASIS_ONLY)
        _, warm = solved(BUSY_DISPATCH.spec, start_snapshots(40), solver_name, start=before)
        assert warm == 0, "HiGHS's optimal basis is every solver's"

    @pytest.mark.parametrize('kept', [pytest.param('run', id='directory'), pytest.param('run.zip', id='zip')])
    def test_an_answer_off_disk_starts_a_solve(self, tmp_path: Path, kept: str) -> None:
        sps.solve(BUSY_DISPATCH.spec, start_snapshots(40), outputs=START_BASIS_ONLY, archive=tmp_path / kept)
        archive = sps.read_archive(tmp_path / kept)
        assert isinstance(archive, sps.types.Result)
        before = archive
        _, warm = solved(BUSY_DISPATCH.spec, start_snapshots(40), 'highs', start=before)
        assert warm == 0, 'the tables on disk are the tables the live answer held'

    def test_a_basis_given_as_tables_starts_an_lp_as_an_answer_does(self, solver_name: str) -> None:
        before, _ = solved(BUSY_DISPATCH.spec, start_snapshots(40), solver_name, outputs=START_BASIS_ONLY)
        start = {reader: _as_tables(before, reader) for reader in ('variable_basis', 'constraint_basis')}
        _, warm = solved(BUSY_DISPATCH.spec, start_snapshots(40), solver_name, start=start)
        assert warm == 0, 'the tables carry the basis the optimum ended on'

    def test_half_a_basis_is_completed_and_reaches_the_optimum(self) -> None:
        """The rows left out start basic and the count is made right, which a solver takes, though it need not pay."""
        before, _ = solved(BUSY_DISPATCH.spec, start_snapshots(40), 'highs', outputs=START_BASIS_ONLY)
        after, _ = solved(
            BUSY_DISPATCH.spec,
            start_snapshots(40),
            'highs',
            start={'variable_basis': _as_tables(before, 'variable_basis')},
        )
        assert after.objective == pytest.approx(before.objective), 'a start moves the route, never the optimum'

    def test_an_lp_answer_without_its_basis_starts_from_its_values(self) -> None:
        before, cold = solved(BUSY_DISPATCH.spec, start_snapshots(40), 'highs')
        _, warm = solved(BUSY_DISPATCH.spec, start_snapshots(40), 'highs', start=before)
        assert warm < cold, 'HiGHS uses a primal that gives every column a value'


#: What each sink does with a start of values for an LP, complete and partial.
#: This is the claim each sink's ``lp_values`` makes, checked against the solve.
LP_VALUES = {
    'highs': {'complete': 'used', 'partial': 'no_gain'},
    'gurobi': {'complete': 'no_gain', 'partial': 'no_gain'},
    'xpress': {'complete': 'no_gain', 'partial': 'refused'},
}


class TestAStartThatIsWarnedOfOrRefused:
    @pytest.mark.parametrize('given', ['complete', 'partial'])
    def test_a_start_of_values_for_an_lp_is_used_warned_of_or_refused_as_its_sink_says(
        self, solver_name: str, given: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from specsolve import _sinks as sinks

        before = sps.solve(BUSY_DISPATCH.spec, start_snapshots(40), solver_name=solver_name)
        primal = before.primal('p')
        start = {'primal': {'p': primal if given == 'complete' else primal.head(primal.height // 2)}}
        expected = LP_VALUES[solver_name][given]
        assert sinks.solver(solver_name).lp_values[given] == expected, 'the sink declares what this test observes'
        if expected == 'refused':
            monkeypatch.setattr(sinks, 'loaded', lambda *_: pytest.fail('the solver loaded before the refusal'))
            with pytest.raises(SpecsolveError, match='leave a column out'):
                sps.solve(BUSY_DISPATCH.spec, start_snapshots(40), solver_name=solver_name, start=start)
            return
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            after = sps.solve(BUSY_DISPATCH.spec, start_snapshots(40), solver_name=solver_name, start=start)
        warned = [w for w in caught if issubclass(w.category, SpecsolveWarning) and 'no gain' in str(w.message)]
        assert bool(warned) == (expected == 'no_gain'), 'the solve warns exactly where no gain is known'
        assert after.objective == pytest.approx(before.objective), 'the sink took the values and still solved'

    def test_an_answer_off_disk_on_a_fresh_model_is_refused_before_the_solver_instances(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Neither an answer read back nor a model never solved bears a mark, and two absent marks are not one solve."""
        from specsolve import _sinks as sinks

        sps.solve(BUSY_DISPATCH.spec, start_snapshots(40), archive=tmp_path / 'answer')
        loaded = sps.read_archive(tmp_path / 'answer')
        monkeypatch.setattr(sinks, 'loaded', lambda *_: pytest.fail('the solver loaded before the refusal'))
        with pytest.raises(SpecsolveError, match='no value at any coordinate'):
            sps.solve(*KNAPSACK.inputs, start=loaded)


INF = np.inf


def _tables(lb: list[float], ub: list[float], senses: list[str]) -> Any:
    """The two projections [`seated`][] reads, and nothing else."""
    return SimpleNamespace(
        dense_columns=lambda _: SimpleNamespace(lb=np.asarray(lb), ub=np.asarray(ub)),
        dense_rows=lambda _: SimpleNamespace(sense=np.asarray([SENSE_CODES[s] for s in senses], dtype=np.int64)),
    )


class TestMakingACarriedBasisOneASolverTakes:
    @pytest.mark.parametrize(
        ('status', 'lb', 'ub', 'expected'),
        [
            pytest.param(AT_LOWER, 0.0, 5.0, 'at_lower', id='a-lower-bound-it-has'),
            pytest.param(AT_UPPER, 0.0, INF, 'at_lower', id='an-upper-bound-it-lost'),
            pytest.param(AT_LOWER, -INF, 5.0, 'at_upper', id='a-lower-bound-it-lost'),
            pytest.param(AT_LOWER, -INF, INF, 'superbasic', id='free-now'),
            pytest.param(AT_UPPER, 3.0, 3.0, 'fixed', id='bounds-now-equal'),
            pytest.param(FIXED, 0.0, 5.0, 'at_lower', id='bounds-no-longer-equal'),
            pytest.param(BASIC, -INF, INF, 'basic', id='basic-stays'),
            pytest.param(SUPERBASIC, 0.0, 5.0, 'superbasic', id='superbasic-stays'),
        ],
    )
    def test_a_nonbasic_column_is_put_at_a_bound_the_model_has(
        self, status: int, lb: float, ub: float, expected: str
    ) -> None:
        columns = seated(_tables([lb], [ub], []), np.asarray([status]), np.asarray([], dtype=np.int8)).columns
        assert BASIS_STATUSES.categories.to_list()[columns[0]] == expected

    def test_a_nonbasic_row_is_at_the_bound_its_sense_gives(self) -> None:
        nonbasic = np.asarray([AT_LOWER, AT_LOWER, AT_UPPER, BASIC])
        rows = seated(_tables([], [], ['<=', '>=', '==', '<=']), np.asarray([], dtype=np.int8), nonbasic).rows
        assert [BASIS_STATUSES.categories.to_list()[code] for code in rows] == [
            'at_upper',
            'at_lower',
            'fixed',
            'basic',
        ], 'a <= row binds at its upper side, a >= row at its lower, an == row at both, and a basic row stays'

    @pytest.mark.parametrize(
        ('columns', 'rows', 'expected'),
        [
            pytest.param(
                [BASIC, AT_LOWER], [AT_UPPER, BASIC], ([BASIC, AT_LOWER], [AT_UPPER, BASIC]), id='one-per-row'
            ),
            pytest.param([BASIC, BASIC], [AT_UPPER], ([BASIC, AT_LOWER], [AT_UPPER]), id='a-nonbasic-row-dropped'),
            pytest.param([AT_LOWER], [AT_UPPER, BASIC], ([AT_LOWER], [BASIC, BASIC]), id='a-basic-column-dropped'),
        ],
    )
    def test_a_carried_basis_has_as_many_basic_statuses_as_rows(
        self, columns: list[int], rows: list[int], expected: tuple
    ) -> None:
        counted = _counted(np.asarray(columns, dtype=np.int8), np.asarray(rows, dtype=np.int8))
        assert ([*counted.columns], [*counted.rows]) == expected, (
            'a surplus leaves from the columns, a shortfall enters as rows'
        )


class TestTheStartOfASweep:
    def test_each_window_starts_from_the_same_window_of_an_earlier_sweep(self, monkeypatch: pytest.MonkeyPatch) -> None:
        earlier = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, outputs=START_BASIS_ONLY)
        warmed = _warmed(monkeypatch)
        again = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, start=earlier)
        assert len(warmed) == len(earlier.keys), 'every window is warmed from a basis'
        assert again.records['objective'].to_list() == pytest.approx(earlier.records['objective'].to_list()), (
            'a start moves the route, never the optimum'
        )

    def test_a_table_over_the_sliced_dimension_starts_each_window_from_the_hours_it_covers(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        earlier = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS)
        tables = {name: earlier.primal(name) for name in WINDOW['variables']}
        given = _warmed(monkeypatch)
        again = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, start={'primal': tables})
        assert len(given) == len(earlier.keys), 'every window is started'
        assert all(not np.isnan(values).any() for values in given), 'each window takes a value for every hour it covers'
        assert again.records['objective'].to_list() == pytest.approx(earlier.records['objective'].to_list()), (
            'a start moves the route, never the optimum'
        )


def _warmed(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every basis or set of values HiGHS is started from, in order."""
    from specsolve._sinks.highs import Highs

    warmed: list[Any] = []
    original = Highs.start

    def start(self: Highs, given: object) -> None:
        if given is not None:
            warmed.append(given)
        original(self, given)

    monkeypatch.setattr(Highs, 'start', start)
    return warmed


def _forgotten(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Every time HiGHS forgets the work it did: a solve that begins from nothing on the solver it kept."""
    from specsolve._sinks.highs import Highs

    forgotten: list[object] = []
    original = Highs.start

    def start(self: Highs, given: object) -> None:
        if given is None:
            forgotten.append(self)
        original(self, given)

    monkeypatch.setattr(Highs, 'start', start)
    return forgotten


SCENARIOS = sps.EachLabel('scenario')


class TestStartPrevious:
    """`start='previous'`: each slice carries on from the one before it."""

    def test_each_slice_carries_on_from_the_one_before_it_unless_start_is_none(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        forgotten = _forgotten(monkeypatch)
        cold = sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIOS, start=None)
        assert len(forgotten) == len(cold.keys) - 1, 'under start=None every slice after the first forgets the work'
        forgotten.clear()
        chained = sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIOS, archive=tmp_path)
        assert not [path.name for path in (tmp_path / 'answer').iterdir() if path.name.endswith('_basis')], (
            'no basis is read to chain the slices, so none is archived'
        )
        assert not forgotten, 'by default every slice after the first carries on in the solver the slice before it left'
        assert chained.records['objective'].to_list() == pytest.approx(cold.records['objective'].to_list()), (
            'a start moves the route, never the optimum'
        )
        with pytest.raises(SpecsolveError, match=r"outputs=\{'basis'\}"):
            chained.variable_basis('p')

    def test_each_window_starts_from_the_window_before_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        forgotten = _forgotten(monkeypatch)
        sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, start='previous')
        assert not forgotten, 'windows of one length keep the solver, so each carries on from the window before it'

    def test_previous_under_an_executor_starts_every_slice_from_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Each slice builds its own model, so there is no solver to carry on in and nothing is matched."""
        warmed = _warmed(monkeypatch)
        with ThreadPoolExecutor(2) as pool:
            sweep = sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIOS, executor=pool)
        assert sweep.records['has_primal'].all()
        assert not warmed, 'no slice is warmed from another'

    @pytest.mark.parametrize(
        ('start', 'match'),
        [
            pytest.param({'primal': {'tkae': START_TWO_ITEMS}}, "unknown variable 'tkae'", id='a-table-solve-refuses'),
            pytest.param('prev', "takes 'previous' as a word", id='another-word'),
        ],
    )
    def test_a_start_refused_stops_the_sweep_before_a_slice_is_built(
        self, monkeypatch: pytest.MonkeyPatch, start: Any, match: str
    ) -> None:
        from specsolve._sweep import solve_over as driver

        monkeypatch.setattr(driver, 'build', lambda *_: pytest.fail('a slice was built before the refusal'))
        with pytest.raises(SpecsolveError, match=match):
            sps.solve_over(KNAPSACK.spec, START_DRAWS, START_BY_DRAW, start=start)
