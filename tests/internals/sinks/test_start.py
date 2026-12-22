"""What a solve begins from: ``start=``, the basis or values a sink is started from, and a re-solve on a kept solver.

Warmth is read off each solver's simplex iteration counter, which is deterministic, and the answer is the oracle.
"""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve import _sinks as sinks
from specsolve._sinks import SOLVERS
from specsolve._sinks.highs import Highs
from specsolve._sinks.solver import AT_LOWER, AT_UPPER, BASIC, BASIS_STATUSES, FIXED, SUPERBASIC, Basis, counted, seated
from specsolve._sinks.tables import SENSE_CODES
from specsolve.errors import NoSolutionError, SpecsolveError, SpecsolveWarning
from tests.helpers import named_spec
from tests.models import (
    BASIS_ONLY,
    BUSY_DISPATCH,
    BUSY_DISPATCH_CAPPED,
    BUSY_GENERATORS,
    BUSY_SNAPSHOTS,
    DISPATCH_SPEC,
    ITEMS,
    KNAPSACK,
    RESHAPING,
    ROOT_ONLY,
    SEEDS,
    SIMPLEX_ITERATIONS,
    START_FULL,
    WINDOW,
    WINDOW_AXIS,
    busy_sources,
    knapsack_sources,
    scenario_sources,
    span_sources,
    start_knapsack_draws,
)

if TYPE_CHECKING:
    from pathlib import Path

    from specsolve.types import Result


def start_snapshots(n: int) -> dict[str, Any]:
    """The first *n* snapshots of [`FULL`][], the same numbers at each."""
    kept = {name: START_FULL[name].filter(pl.col('snapshot') < n) for name in ('cost', 'load')}
    return {**START_FULL, **kept, 'snapshot': list(range(n))}


#: Two items that fit together, worth 8 + 2, far short of the optimum of 56.
START_TWO_ITEMS = pl.DataFrame({'item': ['item1', 'item2'], 'value': [1.0, 1.0]})

#: Two draws of the knapsack, each a whole model.
START_DRAWS = start_knapsack_draws(a=20.0, b=20.0)

START_BY_DRAW = sps.EachLabel('draw')

#: The dispatch LP over 40 snapshots, which makes every solver do simplex work.
DISPATCH_OVER_FORTY_SNAPSHOTS = (BUSY_DISPATCH.spec, start_snapshots(40))

#: The capacity of a draw that cannot be packed at all.
EMPTY_HANDED = -1.0


def solved(spec: dict, given: dict, solver_name: str, **solve: Any) -> tuple[Result, int]:
    """One solve of *spec* on a fresh model, and the simplex iterations it took."""
    with sps.build(spec, given) as model:
        answer = model.solve(solver_name=solver_name, **solve)
        return answer, SIMPLEX_ITERATIONS[solver_name](model._solver)


def _tables(spec: dict[str, Any], given: dict[str, Any]) -> Any:
    """The solver tables of *spec* built on *given*, which outlive the build."""
    with sps.build(spec, given) as built:
        return built._built.tables


def _spied(monkeypatch: pytest.MonkeyPatch, given: str) -> list[Any]:
    """Each basis HiGHS is started from, or each solver it starts from nothing, as *given* is ``basis`` or ``nothing``."""
    calls: list[Any] = []
    original = Highs.start

    def spy(self: Highs, carried: Any) -> Any:
        if given == 'basis' and isinstance(carried, Basis):
            calls.append(carried)
        elif given == 'nothing' and carried is None:
            calls.append(self)
        return original(self, carried)

    monkeypatch.setattr(Highs, 'start', spy)
    return calls


def _basis_from(kind: str, solver_name: str, tmp_path: Path) -> Any:
    """A dispatch answer with its basis: live, off a zip, solved by HiGHS, or as text tables of all or half of it."""
    if kind == 'run.zip':
        sps.solve(*DISPATCH_OVER_FORTY_SNAPSHOTS, outputs=BASIS_ONLY, archive=tmp_path / kind)
        return sps.read_archive(tmp_path / kind)
    before, _ = solved(*DISPATCH_OVER_FORTY_SNAPSHOTS, 'highs' if kind == 'highs' else solver_name, outputs=BASIS_ONLY)
    readers = {'tables': ['variable_basis', 'constraint_basis'], 'half': ['variable_basis']}.get(kind)
    if readers is None:
        return before
    names = {'variable_basis': BUSY_DISPATCH.spec.variables, 'constraint_basis': BUSY_DISPATCH.spec.constraints}
    return {
        reader: {
            name: getattr(before, reader)(name).with_columns(pl.col('value').cast(pl.String)) for name in names[reader]
        }
        for reader in readers
    }


CAPPED = (
    BUSY_DISPATCH_CAPPED.spec,
    start_snapshots(40) | {'cap': pl.DataFrame({'generator': BUSY_GENERATORS, 'value': [1500.0] * 6})},
)


def _as_tables(answer: Result, reader: str) -> dict[str, pl.DataFrame]:
    """Every table *reader* returns off *answer*, a status as plain text: a start as one written elsewhere would be."""
    names = BUSY_DISPATCH.spec.constraints if reader == 'constraint_basis' else BUSY_DISPATCH.spec.variables
    return {name: getattr(answer, reader)(name).with_columns(pl.col('value').cast(pl.String)) for name in names}


def _at_the_root(solver_name: str, **solve: Any) -> Result:
    return sps.solve(*KNAPSACK.inputs, solver_name=solver_name, solver_options=ROOT_ONLY[solver_name], **solve)


def _swept_at_the_root(solver_name: str, start: Any, executor: Any = None) -> sps.types.Sweep:
    return sps.solve_over(
        KNAPSACK.spec,
        START_DRAWS,
        START_BY_DRAW,
        solver_name=solver_name,
        solver_options=ROOT_ONLY[solver_name],
        start=start,
        executor=executor,
    )


def _warmed(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every basis or set of values HiGHS is started from, in order."""
    warmed: list[Any] = []
    original = Highs.start

    def start(self: Highs, given: object) -> None:
        if given is not None:
            warmed.append(given)
        original(self, given)

    monkeypatch.setattr(Highs, 'start', start)
    return warmed


def _shaped(shape: str, tmp_path: Path) -> object:
    """Two items in, the rest out, in *shape*."""
    two_in = {item: float(item in ('item1', 'item2')) for item in ITEMS}
    table = pl.DataFrame({'item': list(two_in), 'value': list(two_in.values())})
    if shape == 'parquet':
        table.write_parquet(tmp_path / 'take.parquet')
        return str(tmp_path / 'take.parquet')
    if shape == 'pandas':
        pytest.importorskip('pandas')
        pytest.importorskip('pyarrow')
        return table.to_pandas()
    return {'polars': table, 'mapping': two_in, 'sequence': list(two_in.values())}[shape]


#: The knapsack's one row, not binding.
FITS = pl.DataFrame({'value': ['basic']})

#: What each sink does with a start of values for an LP, complete and partial: each sink's ``lp_values``.
LP_VALUES = {
    'highs': {'complete': 'used', 'partial': 'no_gain'},
    'gurobi': {'complete': 'no_gain', 'partial': 'no_gain'},
    'xpress': {'complete': 'no_gain', 'partial': 'refused'},
}


def _no_gain(caught: list[warnings.WarningMessage]) -> list[warnings.WarningMessage]:
    return [w for w in caught if issubclass(w.category, SpecsolveWarning) and 'no gain' in str(w.message)]


def _carried(solver_name: str, spec: dict[str, Any], given: dict[str, Any]) -> Any:
    """What one solve leaves in a session closed behind it: a basis, or else the incumbent."""
    tables = _tables(spec, given)
    with SOLVERS[solver_name](tables) as session:
        answer = session.run(tables, basis=True)
    return answer.basis if answer.basis is not None else answer.primal.to_numpy()


class _Refusing:
    """A HiGHS handle refusing the hint *call*, since nothing reachable from the tables makes the real one refuse."""

    def __init__(self, handle: Any, call: str = 'setBasis') -> None:
        self._handle = handle
        self._call = call

    def __getattr__(self, name: str) -> Any:
        import highspy

        return (lambda *hint: highspy.HighsStatus.kError) if name == self._call else getattr(self._handle, name)


HINTS = [
    pytest.param(*BUSY_DISPATCH.inputs, 'setBasis', id='a basis'),
    pytest.param(*KNAPSACK.inputs, 'setSolution', id='an incumbent'),
]


def _sink_tables(lb: list[float], ub: list[float], senses: list[str]) -> Any:
    """The two projections [`seated`][] reads, and nothing else."""
    return SimpleNamespace(
        dense_columns=lambda _: SimpleNamespace(lb=np.asarray(lb), ub=np.asarray(ub)),
        dense_rows=lambda _: SimpleNamespace(sense=np.asarray([SENSE_CODES[s] for s in senses], dtype=np.int64)),
    )


INF = np.inf


def _matched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every start the engine lays onto a build by coordinate, named by how."""
    from specsolve._engine import readback

    calls: list[str] = []
    original = readback._place

    def spied(attached: Any, value: Any, *targets: Any) -> None:
        calls.append('matched_basis' if len(targets) == 2 else 'matched_values')
        return original(attached, value, *targets)

    monkeypatch.setattr(readback, '_place', spied)
    return calls


class TestContract:
    class TestAnLpStartsFromABasis:
        @pytest.mark.parametrize(
            ('solver_name', 'kind', 'target', 'work'),
            [
                pytest.param('gurobi', 'run.zip', DISPATCH_OVER_FORTY_SNAPSHOTS, 'none', id='an-answer-off-a-zip'),
                pytest.param('xpress', 'tables', DISPATCH_OVER_FORTY_SNAPSHOTS, 'none', id='a-basis-given-as-tables'),
                pytest.param('gurobi', 'highs', DISPATCH_OVER_FORTY_SNAPSHOTS, 'none', id='one-solvers-basis-another'),
                pytest.param(
                    'highs', 'answer', (BUSY_DISPATCH.spec, start_snapshots(44)), 'less', id='snapshots-gained'
                ),
                pytest.param('highs', 'answer', (BUSY_DISPATCH.spec, start_snapshots(36)), 'less', id='snapshots-lost'),
                pytest.param('highs', 'answer', CAPPED, 'less', id='a-constraint-gained'),
                pytest.param('highs', 'half', DISPATCH_OVER_FORTY_SNAPSHOTS, None, id='half-a-basis'),
            ],
            indirect=['solver_name'],
        )
        def test_a_basis_starts_an_lp_from_the_coordinates_both_builds_hold(
            self, solver_name, kind, target, work, tmp_path
        ):
            """The statuses cross in one vocabulary; a column gained starts at a bound, a row gained basic (#382)."""
            start = _basis_from(kind, solver_name, tmp_path)
            cold_answer, cold = solved(*target, solver_name=solver_name)
            warm_answer, warm = solved(*target, solver_name=solver_name, start=start)
            assert cold > 0, 'the model must make the simplex work, or warmth would be unobservable'
            if work == 'none':
                assert warm == 0, 'the basis an optimum ended on starts the same model at that optimum'
            elif work == 'less':
                assert warm < cold, 'the shared coordinates carry the work done on them'
            assert warm_answer.objective == pytest.approx(cold_answer.objective), (
                'a start moves the route, never the optimum'
            )

        def test_an_unchanged_model_started_from_its_own_answer_does_no_simplex_work(self, solver_name: str) -> None:
            before, cold = solved(BUSY_DISPATCH.spec, start_snapshots(40), solver_name, outputs=BASIS_ONLY)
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
            before, _ = solved(BUSY_DISPATCH.spec, start_snapshots(40), solver_name, outputs=BASIS_ONLY)
            cold_answer, cold = solved(BUSY_DISPATCH.spec, start_snapshots(now), solver_name)
            warm_answer, warm = solved(BUSY_DISPATCH.spec, start_snapshots(now), solver_name, start=before)
            assert warm < cold, 'the shared coordinates carry the work done on them'
            assert warm_answer.objective == pytest.approx(cold_answer.objective), (
                'a start moves the route, never the optimum'
            )

        def test_a_constraint_gained_enters_without_moving_the_optimum(self, solver_name: str) -> None:
            """A cutting-plane master re-solved after gaining a cut: the case #382 left open."""
            before, _ = solved(BUSY_DISPATCH.spec, start_snapshots(40), solver_name, outputs=BASIS_ONLY)
            capped = start_snapshots(40) | {
                'cap': pl.DataFrame({'generator': BUSY_GENERATORS, 'value': [1500.0] * len(BUSY_GENERATORS)})
            }
            cold_answer, cold = solved(BUSY_DISPATCH_CAPPED.spec, capped, solver_name)
            warm_answer, warm = solved(BUSY_DISPATCH_CAPPED.spec, capped, solver_name, start=before)
            assert warm < cold, 'the rows the cut leaves alone carry their statuses'
            assert warm_answer.objective == pytest.approx(cold_answer.objective), (
                'the cut binds the same way however it starts'
            )

        @pytest.mark.parametrize('kept', [pytest.param('run', id='directory'), pytest.param('run.zip', id='zip')])
        def test_an_answer_off_disk_starts_a_solve(self, tmp_path: Path, kept: str) -> None:
            sps.solve(BUSY_DISPATCH.spec, start_snapshots(40), outputs=BASIS_ONLY, archive=tmp_path / kept)
            archive = sps.read_archive(tmp_path / kept)
            assert isinstance(archive, sps.types.Result)
            before = archive
            _, warm = solved(BUSY_DISPATCH.spec, start_snapshots(40), 'highs', start=before)
            assert warm == 0, 'the tables on disk are the tables the live answer held'

        def test_a_basis_given_as_tables_starts_an_lp_as_an_answer_does(self, solver_name: str) -> None:
            before, _ = solved(BUSY_DISPATCH.spec, start_snapshots(40), solver_name, outputs=BASIS_ONLY)
            start = {reader: _as_tables(before, reader) for reader in ('variable_basis', 'constraint_basis')}
            _, warm = solved(BUSY_DISPATCH.spec, start_snapshots(40), solver_name, start=start)
            assert warm == 0, 'the tables carry the basis the optimum ended on'

        def test_an_lp_answer_without_its_basis_starts_from_its_values(self) -> None:
            before, cold = solved(BUSY_DISPATCH.spec, start_snapshots(40), 'highs')
            _, warm = solved(BUSY_DISPATCH.spec, start_snapshots(40), 'highs', start=before)
            assert warm < cold, 'HiGHS uses a primal that gives every column a value'

    class TestAMixedIntegerModelStartsFromValues:
        @pytest.mark.parametrize(
            ('take', 'objective'),
            [
                pytest.param(None, None, id='nothing-the-control'),
                pytest.param(0.0, 0.0, id='one-number-starts-every-coordinate'),
                pytest.param('an-earlier-answer', 56.0, id='an-earlier-answer-at-its-optimum'),
            ],
        )
        def test_a_root_solve_returns_the_values_it_starts_from(self, solver_name, take, objective) -> None:
            """With heuristics off the root finds nothing of its own, so a start is the incumbent."""
            if take == 'an-earlier-answer':
                start: Any = sps.solve(*KNAPSACK.inputs, solver_name=solver_name)
            else:
                start = None if take is None else {'primal': {'take': take}}
            answer = sps.solve(
                *KNAPSACK.inputs, solver_name=solver_name, solver_options=ROOT_ONLY[solver_name], start=start
            )
            if objective is None:
                assert not answer.has_primal, 'with heuristics off, no incumbent is found at the root'
            else:
                assert answer.objective == pytest.approx(objective), 'the start is the incumbent'

        def test_a_partial_start_is_completed_by_the_solver(self, solver_name: str) -> None:
            answer = _at_the_root(solver_name, start={'primal': {'take': START_TWO_ITEMS}})
            taken = answer.primal('take').filter(pl.col('item').is_in(['item1', 'item2']))['value']
            assert taken.to_list() == pytest.approx([1.0, 1.0]), 'the items the start names stay in'
            assert answer.objective >= 10.0, 'the solver fills in the items the start leaves out'

        def test_an_answer_of_another_model_places_nothing_and_is_refused(self) -> None:
            """Its names match no variable here, so it would start nothing; that is a mistake, not a hint."""
            before = sps.solve(BUSY_DISPATCH.spec, start_snapshots(40))
            with pytest.raises(SpecsolveError, match='no value at any coordinate'):
                sps.solve(*KNAPSACK.inputs, start=before)

    class TestAStartThatIsRefusedOrWarnedOf:
        @pytest.mark.parametrize(
            ('start', 'match'),
            [
                pytest.param(
                    {'take': START_TWO_ITEMS},
                    r"'primal', 'variable_basis', 'constraint_basis', and not 'take'",
                    id='a-key-that-is-no-reader',
                ),
                pytest.param(
                    {'primal': {'tkae': START_TWO_ITEMS}}, "unknown variable 'tkae'.*take", id='a-misspelled-variable'
                ),
                pytest.param(
                    {'constraint_basis': {'fist': FITS}},
                    "under 'constraint_basis' an unknown constraint 'fist'",
                    id='a-misspelled-constraint',
                ),
                pytest.param(
                    {'primal': {'take': START_TWO_ITEMS.rename({'item': 'items'})}},
                    r"missing columns \['item'\]",
                    id='a-column-not-its-dimensions',
                ),
                pytest.param(
                    {
                        'primal': {'take': START_TWO_ITEMS},
                        'constraint_basis': {'fits': FITS.with_columns(value=pl.lit('loose'))},
                    },
                    "the basis status 'loose'",
                    id='a-status-that-is-no-word',
                ),
                pytest.param(
                    {'constraint_basis': {'fits': FITS}}, 'a basis alone', id='a-basis-alone-for-a-mixed-integer-model'
                ),
                pytest.param(
                    {'primal': {'take': START_TWO_ITEMS.with_columns(item=pl.lit('itme1'))}},
                    "'itme1'",
                    id='a-label-the-dimension-lacks',
                ),
                pytest.param(
                    {'primal': {'take': pl.concat([START_TWO_ITEMS, START_TWO_ITEMS])}},
                    'more than one row',
                    id='a-coordinate-twice',
                ),
                pytest.param(
                    {'primal': {'take': [1.0, 0.0]}}, '2 values against 12', id='a-sequence-of-the-wrong-length'
                ),
                pytest.param('prev', "takes 'previous' as a word, and not 'prev'", id='a-word-that-is-not-previous'),
            ],
        )
        def test_a_start_that_cannot_start_the_model_is_refused(self, start: Any, match: str) -> None:
            with pytest.raises(SpecsolveError, match=match):
                sps.solve(*KNAPSACK.inputs, start=start)

        @pytest.mark.parametrize(
            ('outputs', 'kept', 'target', 'match'),
            [
                pytest.param((), 'disk', KNAPSACK.inputs, 'no value at any', id='an-lp-answer-off-disk-on-a-mip'),
                pytest.param(BASIS_ONLY, 'closed', DISPATCH_OVER_FORTY_SNAPSHOTS, 'closed', id='a-closed-answer'),
            ],
        )
        def test_an_answer_that_starts_nothing_is_refused_before_the_solver_loads(
            self, outputs, kept, target, match, tmp_path, monkeypatch
        ) -> None:
            """Names that match no variable would start nothing, a mistake rather than a hint."""
            before = sps.solve(
                *DISPATCH_OVER_FORTY_SNAPSHOTS, outputs=outputs, archive=tmp_path / 'answer' if kept == 'disk' else None
            )
            if kept == 'disk':
                before = sps.read_archive(tmp_path / 'answer')
            else:
                before.close()
            monkeypatch.setattr(sinks, 'loaded', lambda *_: pytest.fail('the solver loaded before the refusal'))
            with pytest.raises(SpecsolveError, match=match):
                sps.solve(*target, start=before)

        @pytest.mark.parametrize('given', ['complete', 'partial'])
        def test_a_start_of_values_for_an_lp_is_used_warned_of_or_refused_as_its_sink_says(
            self, solver_name: str, given: str, monkeypatch: pytest.MonkeyPatch
        ) -> None:
            before = sps.solve(*DISPATCH_OVER_FORTY_SNAPSHOTS, solver_name=solver_name)
            primal = before.primal('p')
            start = {'primal': {'p': primal if given == 'complete' else primal.head(primal.height // 2)}}
            expected = LP_VALUES[solver_name][given]
            assert sinks.solver(solver_name).lp_values[given] == expected, 'the sink declares what this test observes'
            if expected == 'refused':
                monkeypatch.setattr(sinks, 'loaded', lambda *_: pytest.fail('the solver loaded before the refusal'))
                with pytest.raises(SpecsolveError, match='leave a column out'):
                    sps.solve(*DISPATCH_OVER_FORTY_SNAPSHOTS, solver_name=solver_name, start=start)
                return
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                after = sps.solve(*DISPATCH_OVER_FORTY_SNAPSHOTS, solver_name=solver_name, start=start)
            assert bool(_no_gain(caught)) == (expected == 'no_gain'), 'the solve warns exactly where no gain is known'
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

        def test_a_start_from_another_model_lands_nowhere_and_is_refused(self) -> None:
            before = sps.solve(*KNAPSACK.inputs, outputs=BASIS_ONLY)
            with pytest.raises(SpecsolveError, match='no value at any coordinate'):
                sps.solve(BUSY_DISPATCH.spec, start_snapshots(40), start=before)

    class TestWhatASinkIsStartedFrom:
        @pytest.mark.parametrize(
            'carried', [pytest.param(False, id='start-none'), pytest.param(True, id='the-default')]
        )
        def test_a_re_solve_keeps_the_solver_and_forgets_or_carries_on(self, solver_name, carried):
            """``start=None`` forgets the work and repeats it; the default carries on where the last solve ended."""
            with sps.build(*BUSY_DISPATCH.inputs) as model:
                first = model.solve(solver_name=solver_name)
                scratch = SIMPLEX_ITERATIONS[solver_name](model._solver)
                assert scratch > 0, 'the model must make the simplex work, or none of this is observable'
                again = model.solve(solver_name=solver_name, **({} if carried else {'start': None}))
                iterations = SIMPLEX_ITERATIONS[solver_name](model._solver)
                assert iterations < scratch if carried else iterations == scratch, 'carried on, or repeated in full'
                assert model.metrics().solver_instances == 1, 'the loaded solver is kept'
                assert again.objective == pytest.approx(first.objective), 'a start moves the route, never the answer'

    class TestACarriedBasisIsWarm:
        """A carried basis is warm where a fresh session is cold."""

        def test_a_carried_basis_starts_at_the_optimum_not_from_scratch(self, solver_name):
            """The same tables in a fresh session: cold works, warm starts done."""
            tables = _tables(*BUSY_DISPATCH.inputs)
            member = SOLVERS[solver_name]
            first = member(tables)
            try:
                basis = first.run(tables, basis=True).basis
                cold = SIMPLEX_ITERATIONS[solver_name](first)
            finally:
                first.close()

            assert cold > 0, 'the model must make the simplex work, or warmth would be unobservable'
            assert basis is not None, 'an LP solve leaves a basis to carry'

            fresh = member(tables)
            try:
                fresh.start(basis)
                fresh.run(tables)
                assert SIMPLEX_ITERATIONS[solver_name](fresh) == 0, (
                    'a carried basis starts at the optimum, not from scratch'
                )
            finally:
                fresh.close()

        def test_a_carried_basis_answers_what_the_cold_session_answered(self, solver_name):
            """A carry moves the route, never the answer — the oracle for the carry."""
            tables = _tables(*BUSY_DISPATCH.inputs)
            member = SOLVERS[solver_name]
            first = member(tables)
            try:
                cold = first.run(tables, basis=True)
            finally:
                first.close()
            assert cold.basis is not None

            fresh = member(tables)
            try:
                fresh.start(cold.basis)
                warm = fresh.run(tables)
                assert warm.objective == pytest.approx(cold.objective), 'the carried basis reached a different optimum'
                assert warm.primal.to_list() == pytest.approx(cold.primal.to_list()), 'and a different vertex'
            finally:
                fresh.close()

    class TestWhatAReSolveBeginsFrom:
        """Nothing, or the answer before it."""

        def test_a_re_solve_carries_on_in_the_solver_by_default(self, solver_name, monkeypatch):
            """Nothing is read or matched: the solver still holds where the last solve ended."""
            with sps.build(*BUSY_DISPATCH.inputs) as model:
                first = model.solve(solver_name=solver_name)
                scratch = SIMPLEX_ITERATIONS[solver_name](model._solver)
                matched = _matched(monkeypatch)

                carried = model.solve(solver_name=solver_name)
                assert SIMPLEX_ITERATIONS[solver_name](model._solver) < scratch, (
                    'carrying the last solve on must cost less work than starting over, or it buys nothing'
                )
                assert model.metrics().solver_instances == 1, 'carrying on keeps the solver too'
                assert not matched, 'the solver still holds the answer, so nothing is laid onto the build'
                assert carried.objective == pytest.approx(first.objective), 'a start moves the route, never the answer'

        @pytest.mark.parametrize(
            'last', [pytest.param(True, id='the-last-answer'), pytest.param(False, id='an-older-answer')]
        )
        def test_an_answer_given_is_matched(self, monkeypatch, last):
            """An answer given as `start=` is laid onto the build by coordinate, even the model's last."""
            with sps.build(*BUSY_DISPATCH.inputs) as model:
                given = model.solve(outputs={'basis'})
                if not last:
                    model.solve()
                matched = _matched(monkeypatch)
                model.solve(start=given)
            assert matched == ['matched_basis'], 'the answer starts the solve from its basis'

        @pytest.mark.parametrize(
            ('updates', 'options'),
            [
                pytest.param([36], False, id='snapshots-lost'),
                pytest.param([44], False, id='snapshots-gained'),
                pytest.param([36, 38], False, id='two-updates-before-a-solve'),
                pytest.param([], True, id='other-options'),
                pytest.param([36], True, id='snapshots-lost-under-other-options'),
            ],
        )
        @pytest.mark.parametrize(
            ('start', 'carried'), [pytest.param('previous', True, id='previous'), pytest.param(None, False, id='none')]
        )
        def test_a_solver_loaded_again_starts_from_the_basis_the_one_before_ended_on(
            self, solver_name, monkeypatch, updates, options, start, carried
        ):
            """The default carries the basis onto the new build by index, in place or loaded again, matching nothing by coordinate; ``None`` begins from nothing."""
            given = SEEDS[solver_name] if options else None
            loads = 2 if options or solver_name not in RESHAPING else 1
            now = updates[-1] if updates else 40
            cold_answer, cold = solved(BUSY_DISPATCH.spec, start_snapshots(now), solver_name, solver_options=given)
            with sps.build(BUSY_DISPATCH.spec, start_snapshots(40)) as model:
                model.solve(solver_name=solver_name)
                for n in updates:
                    model.update(start_snapshots(n))
                matched = _matched(monkeypatch)
                again = model.solve(solver_name=solver_name, solver_options=given, start=start)
                warm = SIMPLEX_ITERATIONS[solver_name](model._solver)
                assert model.metrics().solver_instances == loads, 'snapshots lost or gained reshape a solver that can'
            assert cold > 0, 'the model must make the simplex work, or warmth would be unobservable'
            if carried:
                assert warm < cold, 'the basis carries the work done on the coordinates both builds hold'
            else:
                assert warm == cold, 'start=None begins from nothing'
            assert not matched, 'the basis crosses by index, so nothing is laid onto the build by coordinate'
            assert again.objective == pytest.approx(cold_answer.objective), 'a start moves the route, never the optimum'

        @pytest.mark.parametrize(
            ('options', 'loads'),
            [pytest.param(None, 1, id='in-place'), pytest.param(SEEDS['highs'], 2, id='loaded-again')],
        )
        def test_a_model_an_update_made_discrete_starts_from_no_basis(self, monkeypatch, options, loads):
            """An integer variable its `where:` admitted nowhere is built once an update admits it, and a basis starts no MIP."""
            spec = override(
                BUSY_DISPATCH.spec,
                [
                    {
                        'parameters': {'gate': {'dims': ['generator'], 'dtype': 'bool', 'missing': False}},
                        'variables': {'on': {'dims': ['generator'], 'where': 'gate', 'domain': 'integer'}},
                    }
                ],
            )
            closed = pl.DataFrame({'generator': BUSY_GENERATORS, 'value': [False] * len(BUSY_GENERATORS)})
            with sps.build(spec, BUSY_DISPATCH.sources | {'gate': closed}) as model:
                model.solve()
                started = _spied(monkeypatch, 'basis')
                opened = closed.with_columns(value=pl.col('generator') == BUSY_GENERATORS[0])
                again = model.update({'gate': opened}).solve(solver_options=options)
                assert model.metrics().solver_instances == loads, (
                    'the integer column is added in place, or loaded again'
                )
            assert not started, 'a mixed-integer model starts from values, never from a basis'
            assert again.has_primal

        def test_the_basis_one_sink_ended_on_starts_another(self, solver_name):
            if solver_name == 'highs':
                pytest.skip('the first solve is on highs')
            _, cold = solved(*BUSY_DISPATCH.inputs, solver_name)
            with sps.build(*BUSY_DISPATCH.inputs) as model:
                first = model.solve(solver_name='highs')
                again = model.solve(solver_name=solver_name)
                assert SIMPLEX_ITERATIONS[solver_name](model._solver) < cold, 'the basis crosses in one vocabulary'
            assert again.objective == pytest.approx(first.objective), 'a start moves the route, never the optimum'

    class TestTheMixedIntegerArm:
        """No valid basis survives one, and the incumbent crosses instead."""

        def test_a_mixed_integer_solve_carries_an_incumbent_not_a_basis(self, solver_name):
            tables = _tables(*KNAPSACK.inputs)
            member = SOLVERS[solver_name]
            first = member(tables)
            try:
                before = first.run(tables, basis=True)
            finally:
                first.close()

            assert before.basis is None, 'a solved MIP leaves no valid basis on any solver'
            assert before.primal is not None, 'what crosses a MIP rebuild is the incumbent'

            fresh = member(tables)
            try:
                fresh.start(before.primal.to_numpy())
                assert fresh.run(tables).objective == pytest.approx(before.objective), (
                    'an incumbent bounds the search, never the answer'
                )
            finally:
                fresh.close()

    class TestTheStartOfASweep:
        @pytest.mark.parametrize('given', ['a-sweep', 'an-answer'])
        def test_each_slice_stopped_at_its_root_returns_its_start(self, given: str) -> None:
            """A sweep starts each slice from its own slice of an earlier sweep, and one answer starts every slice."""
            if given == 'a-sweep':
                start: Any = sps.solve_over(KNAPSACK.spec, START_DRAWS, START_BY_DRAW)
                expected = start.records['objective'].to_list()
            else:
                start = sps.solve(*KNAPSACK.inputs)
                expected = [start.objective] * 2
            sweep = sps.solve_over(
                KNAPSACK.spec, START_DRAWS, START_BY_DRAW, solver_options=ROOT_ONLY['highs'], start=start
            )
            assert sweep.records['objective'].to_list() == pytest.approx(expected), 'each slice returns its start'

        def test_each_window_starts_from_the_same_window_of_an_earlier_sweep(self, monkeypatch) -> None:
            earlier = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, outputs=BASIS_ONLY)
            started = _spied(monkeypatch, 'basis')
            again = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, start=earlier)
            assert len(started) == len(earlier.keys), 'every window is started'
            assert again.records['objective'].to_list() == pytest.approx(earlier.records['objective'].to_list()), (
                'a start moves the route, never the optimum'
            )

        @pytest.mark.parametrize(
            'start',
            [
                pytest.param({'a': 20.0}, id='a-sweep-short-of-a-key'),
                pytest.param({'a': 20.0, 'b': EMPTY_HANDED}, id='a-sweep-with-a-slice-that-left-no-values'),
                pytest.param(None, id='a-table-short-of-a-key'),
            ],
        )
        def test_a_slice_its_start_leaves_no_row_starts_from_nothing_with_a_warning(self, start) -> None:
            """A missing start costs the slice its head start, not the sweep its answer."""
            if start is None:
                given: Any = {'primal': {'take': START_TWO_ITEMS.with_columns(draw=pl.lit('a'))}}
            else:
                given = sps.solve_over(KNAPSACK.spec, start_knapsack_draws(**start), START_BY_DRAW)
            with pytest.warns(SpecsolveWarning, match=r"start= gives the slices \['b'\] no row"):
                sweep = sps.solve_over(KNAPSACK.spec, START_DRAWS, START_BY_DRAW, start=given)
            assert sweep.records['has_primal'].to_list() == [True, True], 'both draws solve, the second from nothing'

        def test_a_table_covering_one_window_starts_that_window_and_says_which_start_from_nothing(self) -> None:
            """A window's own table is over the dimension's labels, so it is cut like any other."""
            earlier = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS)
            first = earlier.primal('soc', per_window=True).filter(pl.col('snapshot_start') == 0).drop('snapshot_start')
            with (
                pytest.warns(sps.errors.SpecsolveWarning, match='a partial start of values for an LP'),
                pytest.warns(sps.errors.SpecsolveWarning, match=r'start= gives the slices \[4, 8\] no row'),
            ):
                again = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, start={'primal': {'soc': first}})
            assert again.records['has_primal'].all(), 'a start changes how a slice gets to its optimum, never whether'

        def test_a_table_over_the_sliced_dimension_starts_each_window_from_the_hours_it_covers(
            self,
            monkeypatch: pytest.MonkeyPatch,
        ) -> None:
            earlier = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS)
            tables = {name: earlier.primal(name) for name in WINDOW.variables}
            given = _warmed(monkeypatch)
            again = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, start={'primal': tables})
            assert len(given) == len(earlier.keys), 'every window is started'
            assert all(not np.isnan(values).any() for values in given), (
                'each window takes a value for every hour it covers'
            )
            assert again.records['objective'].to_list() == pytest.approx(earlier.records['objective'].to_list()), (
                'a start moves the route, never the optimum'
            )

        @pytest.mark.parametrize(
            'how',
            [
                pytest.param(None, id='serial'),
                pytest.param('threads', id='threads'),
                pytest.param('processes', id='processes'),
            ],
        )
        def test_each_slice_starts_from_its_slice_of_an_earlier_sweep(self, how: str | None) -> None:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            earlier = sps.solve_over(KNAPSACK.spec, START_DRAWS, START_BY_DRAW)
            if how is None:
                sweep = _swept_at_the_root('highs', earlier)
            else:
                pool = (
                    ThreadPoolExecutor(2)
                    if how == 'threads'
                    else ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn'))
                )
                with pool:
                    sweep = _swept_at_the_root('highs', earlier, pool)
            assert sweep.records['objective'].to_list() == pytest.approx(earlier.records['objective'].to_list()), (
                'each slice, stopped at its root, returns its slice of the earlier sweep as its incumbent'
            )

        def test_an_archived_window_sweep_starts_a_sweep_from_its_answer(self, tmp_path: Path) -> None:
            earlier = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, archive=tmp_path / 'run.zip')
            archived = sps.read_archive(tmp_path / 'run.zip')
            assert isinstance(archived, sps.types.Sweep)
            again = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, start=archived)
            assert again.records['objective'].to_list() == pytest.approx(earlier.records['objective'].to_list()), (
                'the answer over the hours is all a window needs, kept windows or not'
            )

    class TestStartPrevious:
        """`start='previous'`: each slice carries on from the one before it."""

        def test_each_slice_carries_on_from_the_one_before_it_unless_start_is_none(self, monkeypatch, tmp_path) -> None:
            given = (DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'))
            forgotten = _spied(monkeypatch, 'nothing')
            cold = sps.solve_over(*given, start=None)
            assert len(forgotten) == len(cold.keys) - 1, 'under start=None every slice after the first forgets the work'
            forgotten.clear()
            chained = sps.solve_over(*given, archive=tmp_path)
            assert not [path.name for path in (tmp_path / 'answer').iterdir() if path.name.endswith('_basis')], (
                'no basis is read to chain the slices, so none is archived'
            )
            assert not forgotten, 'by default every slice after the first carries on in the solver the one before left'
            assert chained.records['objective'].to_list() == pytest.approx(cold.records['objective'].to_list()), (
                'a start moves the route, never the optimum'
            )
            with pytest.raises(SpecsolveError, match=r"outputs=\{'basis'\}"):
                chained.variable_basis('p')

        def test_a_slice_after_one_that_left_no_values_still_solves(self, monkeypatch):
            warmed = _spied(monkeypatch, 'basis')
            sweep = sps.solve_over(KNAPSACK.spec, start_knapsack_draws(a=20.0, b=EMPTY_HANDED, c=20.0), START_BY_DRAW)
            assert sweep.records['has_primal'].to_list() == [True, False, True], 'every slice that can be solved is'
            assert not warmed, 'no slice is warmed from another'

        @pytest.mark.parametrize(
            ('start', 'match'),
            [
                pytest.param(
                    {'primal': {'tkae': START_TWO_ITEMS}}, "unknown variable 'tkae'", id='a-table-solve-refuses'
                ),
                pytest.param('prev', "takes 'previous' as a word, and not 'prev'", id='another-word'),
            ],
        )
        def test_a_start_refused_stops_the_sweep_before_a_slice_is_built(self, monkeypatch, start, match) -> None:
            from specsolve._sweep import solve_over as driver

            monkeypatch.setattr(driver, 'build', lambda *_: pytest.fail('a slice was built before the refusal'))
            with pytest.raises(SpecsolveError, match=match):
                sps.solve_over(KNAPSACK.spec, START_DRAWS, START_BY_DRAW, start=start)

        def test_each_window_starts_from_the_window_before_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
            forgotten = _spied(monkeypatch, 'nothing')
            sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, start='previous')
            assert not forgotten, 'windows of one length keep the solver, so each carries on from the window before it'

        def test_previous_under_an_executor_starts_every_slice_from_nothing(
            self, monkeypatch: pytest.MonkeyPatch
        ) -> None:
            """Each slice builds its own model, so there is no solver to carry on in and nothing is matched."""
            warmed = _warmed(monkeypatch)
            with ThreadPoolExecutor(2) as pool:
                sweep = sps.solve_over(DISPATCH_SPEC, scenario_sources(), sps.EachLabel('scenario'), executor=pool)
            assert sweep.records['has_primal'].all()
            assert not warmed, 'no slice is warmed from another'


class TestRefusals:
    class TestAStartThatIsRefusedOrWarnedOf:
        def test_a_closed_model_is_refused_before_the_names_of_its_start(self) -> None:
            """A closed model refuses a start of tables before it reads the names the start gives (#2369)."""
            model = sps.build(*DISPATCH_OVER_FORTY_SNAPSHOTS)
            model.close()
            with pytest.raises(SpecsolveError) as refused:
                model.solve(start={'bogus': {}})
            assert 'no built model to start' in str(refused.value), 'the closed model is named, not the reader bogus'

        @pytest.mark.parametrize(
            'last', [pytest.param(True, id='the-last-answer'), pytest.param(False, id='an-older-answer')]
        )
        def test_a_start_from_an_answer_with_no_values_is_refused(self, last):
            """An infeasible answer gives nothing to start from, whether or not it is the model's last."""
            with sps.build(*BUSY_DISPATCH.inputs) as model:
                sources = busy_sources()
                infeasible = model.update({'load': sources['load'].with_columns(pl.col('value') * 100)}).solve()
                assert not infeasible.has_primal, 'a load past every generator leaves no values'
                if not last:
                    model.solve()
                with pytest.raises(NoSolutionError):
                    model.solve(start=infeasible)

        def test_a_start_from_an_older_answer_with_no_values_is_refused(self):
            with sps.build(*BUSY_DISPATCH.inputs) as model:
                infeasible = model.update({'load': busy_sources()['load'].with_columns(pl.col('value') * 100)}).solve()
                assert not infeasible.has_primal, 'a load past every generator leaves no values'
                model.solve()
                with pytest.raises(NoSolutionError):
                    model.solve(start=infeasible)

    class TestWhatASinkIsStartedFrom:
        @pytest.mark.parametrize(
            ('spec', 'given', 'other'),
            [
                pytest.param(
                    *BUSY_DISPATCH.inputs,
                    (BUSY_DISPATCH.spec, busy_sources(BUSY_SNAPSHOTS, BUSY_GENERATORS[:5])),
                    id='a column short',
                ),
                pytest.param(
                    *BUSY_DISPATCH.inputs, BUSY_DISPATCH_CAPPED.inputs, id='rows extra under the same columns'
                ),
                pytest.param(
                    *KNAPSACK.inputs, (KNAPSACK.spec, knapsack_sources(ITEMS[:8])), id='an incumbent for others'
                ),
            ],
        )
        def test_a_start_for_a_differently_shaped_model_is_refused(self, solver_name, spec, given, other):
            """A basis and an incumbent are positional, so a wrong span is a start about a different model."""
            carried = _carried(solver_name, spec, given)
            with (
                SOLVERS[solver_name](_tables(*other)) as session,
                pytest.raises(SpecsolveError, match='does not span the model'),
            ):
                session.start(carried)

        @pytest.mark.parametrize(
            ('spec', 'given', 'other'),
            [
                pytest.param(
                    *BUSY_DISPATCH.inputs,
                    (BUSY_DISPATCH.spec, busy_sources(BUSY_SNAPSHOTS, BUSY_GENERATORS[:5])),
                    id='a column short',
                ),
                pytest.param(
                    *BUSY_DISPATCH.inputs,
                    BUSY_DISPATCH_CAPPED.inputs,
                    id='rows extra under the same columns',
                ),
                pytest.param(
                    *KNAPSACK.inputs,
                    (KNAPSACK.spec, knapsack_sources(ITEMS[:8])),
                    id='an incumbent for other items',
                ),
            ],
        )
        def test_a_start_for_a_differently_shaped_model_is_refused_with_how_many_values_it_has(
            self, solver_name, spec, given, other
        ):
            """A basis and an incumbent are positional, so a wrong span is a start about a different model."""
            carried = _carried(solver_name, spec, given)
            other_spec, other_given = other
            tables = _tables(other_spec, other_given)
            session = SOLVERS[solver_name](tables)
            try:
                with pytest.raises(sps.errors.SpecsolveError, match='values for a model with'):
                    session.start(carried)
            finally:
                session.close()

        def test_a_hint_the_solver_refuses_is_loud_not_a_silent_cold_start(self):
            carried = _carried('highs', *BUSY_DISPATCH.inputs)
            with Highs(_tables(*BUSY_DISPATCH.inputs)) as session:
                session.handle = _Refusing(session.handle)
                with pytest.raises(SpecsolveError, match='refused'):
                    session.start(carried)

        @pytest.mark.parametrize(('spec', 'given', 'call'), HINTS)
        def test_a_basis_or_an_incumbent_the_solver_refuses_is_loud_not_a_silent_cold_start(self, spec, given, call):
            """The `_accepted` guard: a refused hint raises instead of solving cold."""
            tables = _tables(spec, given)
            member = SOLVERS['highs']
            session = member(tables)
            try:
                answer = session.run(tables, basis=True)
                session.handle = _Refusing(session.handle, call)
                with pytest.raises(sps.errors.SpecsolveError, match='refused'):
                    session.start(answer.basis if answer.basis is not None else answer.primal.to_numpy())
            finally:
                session.close()


class TestEdgeCases:
    class TestAnLpStartsFromABasis:
        def test_an_entry_whose_dims_changed_starts_as_new(self) -> None:
            """Its coordinates are not the earlier ones, so none of its statuses carry, and the rest still do."""
            scalar = named_spec(
                'scalar',
                {'constraints': {'cap': {'dims': [], 'expression': 'x <= 3'}}, 'objective': {'sense': 'maximize'}},
            )
            indexed = named_spec(
                'over_g',
                {
                    'constraints': {'cap': {'dims': [], 'expression': 'sum(x, over=g) <= 3'}},
                    'objective': {'sense': 'maximize'},
                },
            )
            before = sps.solve(scalar, {}, outputs=BASIS_ONLY)
            with sps.solve(indexed, {'g': ['a', 'b']}, start=before) as after:
                assert after.objective == pytest.approx(3.0), 'the cap binds however the sum is split'

        def test_one_solvers_basis_starts_another(self, solver_name: str) -> None:
            """The statuses cross in one vocabulary, so the solver that read them need not be the one that takes them."""
            before, _ = solved(BUSY_DISPATCH.spec, start_snapshots(40), 'highs', outputs=BASIS_ONLY)
            _, warm = solved(BUSY_DISPATCH.spec, start_snapshots(40), solver_name, start=before)
            assert warm == 0, "HiGHS's optimal basis is every solver's"

    class TestAMixedIntegerModelStartsFromValues:
        @pytest.mark.parametrize('shape', ['polars', 'pandas', 'parquet', 'mapping', 'sequence'])
        def test_a_start_takes_every_shape_a_parameter_takes(
            self, solver_name: str, shape: str, tmp_path: Path
        ) -> None:
            """Read by the same reader as a parameter's source, whatever its shape."""
            answer = sps.solve(
                *KNAPSACK.inputs,
                solver_name=solver_name,
                solver_options=ROOT_ONLY[solver_name],
                start={'primal': {'take': _shaped(shape, tmp_path)}},
            )
            assert answer.objective == pytest.approx(10.0), 'the start, worth 8 + 2, is the incumbent'

    class TestAStartThatIsRefusedOrWarnedOf:
        @pytest.mark.parametrize('caller', ['model-solve', 'solve', 'solve-over'])
        def test_the_warning_of_a_start_with_no_gain_names_the_callers_line(self, caller: str) -> None:
            primal = sps.solve(*DISPATCH_OVER_FORTY_SNAPSHOTS).primal('p')
            start = {'primal': {'p': primal.head(primal.height // 2)}}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                if caller == 'model-solve':
                    with sps.build(*DISPATCH_OVER_FORTY_SNAPSHOTS) as model:
                        model.solve(start=start)
                elif caller == 'solve':
                    sps.solve(*DISPATCH_OVER_FORTY_SNAPSHOTS, start=start)
                else:
                    sps.solve_over(
                        *DISPATCH_OVER_FORTY_SNAPSHOTS, sps.EachWindow('snapshot', horizon=40, lookahead=0), start=start
                    )
            assert [w.filename for w in _no_gain(caught)] == [__file__], 'one warning, attributed to the caller'

    class TestWhatASinkIsStartedFrom:
        @pytest.mark.parametrize(
            ('status', 'lb', 'ub', 'sense', 'expected'),
            [
                pytest.param(AT_LOWER, 0.0, 5.0, None, 'at_lower', id='a-lower-bound-it-has'),
                pytest.param(AT_UPPER, 0.0, INF, None, 'at_lower', id='an-upper-bound-it-lost'),
                pytest.param(AT_LOWER, -INF, 5.0, None, 'at_upper', id='a-lower-bound-it-lost'),
                pytest.param(AT_LOWER, -INF, INF, None, 'superbasic', id='free-now'),
                pytest.param(AT_UPPER, 3.0, 3.0, None, 'fixed', id='bounds-now-equal'),
                pytest.param(FIXED, 0.0, 5.0, None, 'at_lower', id='bounds-no-longer-equal'),
                pytest.param(BASIC, -INF, INF, None, 'basic', id='basic-stays'),
                pytest.param(SUPERBASIC, 0.0, 5.0, None, 'superbasic', id='superbasic-stays'),
                pytest.param(AT_LOWER, None, None, '<=', 'at_upper', id='a-le-row-binds-at-its-upper-side'),
                pytest.param(AT_LOWER, None, None, '>=', 'at_lower', id='a-ge-row-at-its-lower'),
                pytest.param(AT_UPPER, None, None, '==', 'fixed', id='an-eq-row-at-both'),
                pytest.param(BASIC, None, None, '<=', 'basic', id='a-basic-row-stays'),
            ],
        )
        def test_a_nonbasic_status_is_put_at_a_bound_the_model_has(self, status, lb, ub, sense, expected) -> None:
            """A column at a bound it still has, else the one it gained; a row at the bound its sense gives."""
            none = np.asarray([], dtype=np.int8)
            if sense is None:
                code = seated(_sink_tables([lb], [ub], []), np.asarray([status]), none).columns[0]
            else:
                code = seated(_sink_tables([], [], [sense]), none, np.asarray([status])).rows[0]
            assert BASIS_STATUSES.categories.to_list()[code] == expected

        def test_a_nonbasic_row_is_at_the_bound_its_sense_gives(self) -> None:
            nonbasic = np.asarray([AT_LOWER, AT_LOWER, AT_UPPER, BASIC])
            rows = seated(_sink_tables([], [], ['<=', '>=', '==', '<=']), np.asarray([], dtype=np.int8), nonbasic).rows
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
        def test_a_carried_basis_has_as_many_basic_statuses_as_rows(self, columns, rows, expected) -> None:
            laid = counted(np.asarray(columns, dtype=np.int8), np.asarray(rows, dtype=np.int8))
            assert ([*laid.columns], [*laid.rows]) == expected, (
                'a surplus leaves from the columns, a shortfall enters as rows'
            )
