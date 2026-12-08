"""What a solve begins from: ``start=``, the basis or values a sink is started from, and a re-solve on a kept solver.

An LP starts from an earlier answer's basis and a mixed-integer model from values, by coordinate. Warmth is read off
each solver's simplex iteration counter, which is deterministic, and the answer is the oracle.
"""

from __future__ import annotations

import multiprocessing
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pytest
import yaml

import specsolve as sps
from specsolve import _sinks as sinks
from specsolve._engine import readback
from specsolve._engine.readback import _counted
from specsolve._sinks import SOLVERS
from specsolve._sinks.highs import Highs
from specsolve._sinks.solver import AT_LOWER, AT_UPPER, BASIC, BASIS_STATUSES, FIXED, SUPERBASIC, Basis, seated
from specsolve._sinks.tables import SENSE_CODES
from specsolve.errors import NoSolutionError, SpecsolveError, SpecsolveWarning
from tests.fixtures import DISPATCH_SPEC
from tests.models import (
    BUSY_DISPATCH,
    BUSY_DISPATCH_CAPPED,
    BUSY_GENERATORS,
    BUSY_SNAPSHOTS,
    ITEMS,
    KNAPSACK,
    ROOT_ONLY,
    SIMPLEX_ITERATIONS,
    START_BASIS_ONLY,
    START_BY_DRAW,
    START_DRAWS,
    START_TWO_ITEMS,
    WINDOW,
    WINDOW_AXIS,
    busy_sources,
    knapsack_sources,
    scenario_sources,
    span_sources,
    start_knapsack_draws,
    start_snapshots,
)

if TYPE_CHECKING:
    from pathlib import Path

    from specsolve.types import Result

SCENARIOS = sps.EachLabel('scenario')

#: The capacity of a draw that cannot be packed at all.
EMPTY_HANDED = -1.0

#: The two items worth 8 + 2 in, every other out: the knapsack's start as each shape a parameter's source takes.
TWO_IN = {item: 1.0 if item in ('item1', 'item2') else 0.0 for item in ITEMS}


def solved(spec: dict, given: dict, solver_name: str, **solve: Any) -> tuple[Result, int]:
    """One solve of *spec* on a fresh model, and the simplex iterations it took."""
    with sps.build(spec, given) as model:
        answer = model.solve(solver_name=solver_name, **solve)
        return answer, SIMPLEX_ITERATIONS[solver_name](model._solver)


def _as_tables(answer: Result, reader: str) -> dict[str, pl.DataFrame]:
    """Every table *reader* returns off *answer*, a status as plain text: a start as one written elsewhere would be."""
    names = BUSY_DISPATCH.spec['constraints'] if reader == 'constraint_basis' else BUSY_DISPATCH.spec['variables']
    return {name: getattr(answer, reader)(name).with_columns(pl.col('value').cast(pl.String)) for name in names}


def _tables(spec: dict[str, Any], given: dict[str, Any]) -> Any:
    """The solver tables of *spec* built on *given*, which outlive the build."""
    with sps.build(spec, given) as built:
        return built._built.tables


def _spied(monkeypatch: pytest.MonkeyPatch, method: str) -> list[Any]:
    """What each call of HiGHS's *method* was handed, or the solver itself for a method that takes nothing."""
    calls: list[Any] = []
    original = getattr(Highs, method)

    def spy(self: Highs, *args: Any) -> Any:
        calls.append(args[0] if args else self)
        return original(self, *args)

    monkeypatch.setattr(Highs, method, spy)
    return calls


def _matched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every start the engine lays onto a build by coordinate, named by how."""
    calls: list[str] = []
    for name in ('matched_basis', 'matched_values'):
        original = getattr(readback, name)

        def spied(*args: Any, _original: Any = original, _name: str = name, **kwargs: Any) -> Any:
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(readback, name, spied)
    return calls


def _pool(how: str | None) -> Any:
    """No executor, or a pool of two threads or two spawned processes."""
    if how == 'threads':
        return ThreadPoolExecutor(2)
    if how == 'processes':
        return ProcessPoolExecutor(2, mp_context=multiprocessing.get_context('spawn'))
    return nullcontext()


def _basis_from(kind: str, solver_name: str, tmp_path: Path) -> Any:
    """An answer over 40 snapshots with its basis, solved by *solver_name* or HiGHS, live, off disk or as tables."""
    if kind in ('run', 'run.zip'):
        sps.solve(BUSY_DISPATCH.spec, start_snapshots(40), outputs=START_BASIS_ONLY, archive=tmp_path / kind)
        archived = sps.read_archive(tmp_path / kind)
        assert isinstance(archived, sps.types.Result)
        return archived
    by = 'highs' if kind == 'highs' else solver_name
    before, _ = solved(BUSY_DISPATCH.spec, start_snapshots(40), by, outputs=START_BASIS_ONLY)
    if kind == 'tables':
        return {reader: _as_tables(before, reader) for reader in ('variable_basis', 'constraint_basis')}
    return before


CAPPED = (
    BUSY_DISPATCH_CAPPED.spec,
    start_snapshots(40) | {'cap': pl.DataFrame({'generator': BUSY_GENERATORS, 'value': [1500.0] * 6})},
)


class TestAnLpStartsFromABasis:
    @pytest.mark.parametrize(
        ('kind', 'target', 'work'),
        [
            pytest.param('answer', (BUSY_DISPATCH.spec, start_snapshots(40)), 'none', id='its-own-answer'),
            pytest.param('highs', (BUSY_DISPATCH.spec, start_snapshots(40)), 'none', id='one-solvers-basis-another'),
            pytest.param('run', (BUSY_DISPATCH.spec, start_snapshots(40)), 'none', id='an-answer-off-disk'),
            pytest.param('run.zip', (BUSY_DISPATCH.spec, start_snapshots(40)), 'none', id='an-answer-off-a-zip'),
            pytest.param('tables', (BUSY_DISPATCH.spec, start_snapshots(40)), 'none', id='a-basis-given-as-tables'),
            pytest.param('answer', (BUSY_DISPATCH.spec, start_snapshots(44)), 'less', id='snapshots-gained'),
            pytest.param('answer', (BUSY_DISPATCH.spec, start_snapshots(36)), 'less', id='snapshots-lost'),
            pytest.param('answer', CAPPED, 'less', id='a-constraint-gained'),
        ],
    )
    def test_a_basis_starts_an_lp_from_the_coordinates_both_builds_hold(
        self, solver_name, kind, target, work, tmp_path
    ):
        """The statuses cross in one vocabulary; a column gained starts at a bound, a row gained basic (#382)."""
        start = _basis_from(kind, solver_name, tmp_path)
        cold_answer, cold = solved(*target, solver_name)
        warm_answer, warm = solved(*target, solver_name, start=start)
        assert cold > 0, 'the model must make the simplex work, or warmth would be unobservable'
        if work == 'none':
            assert warm == 0, 'the basis an optimum ended on starts the same model at that optimum'
        else:
            assert warm < cold, 'the shared coordinates carry the work done on them'
        assert warm_answer.objective == pytest.approx(cold_answer.objective), (
            'a start moves the route, never the optimum'
        )

    @pytest.mark.parametrize(
        'half', [pytest.param(True, id='half-a-basis'), pytest.param(False, id='an-lp-answer-without-its-basis')]
    )
    def test_less_than_a_basis_reaches_the_optimum(self, half: bool) -> None:
        """The rows left out of half a basis start basic, which need not pay; an answer with no basis starts from values."""
        outputs = START_BASIS_ONLY if half else ()
        before, cold = solved(BUSY_DISPATCH.spec, start_snapshots(40), 'highs', outputs=outputs)
        start = {'variable_basis': _as_tables(before, 'variable_basis')} if half else before
        after, warm = solved(BUSY_DISPATCH.spec, start_snapshots(40), 'highs', start=start)
        assert after.objective == pytest.approx(before.objective), 'a start moves the route, never the optimum'
        assert half or warm < cold, 'HiGHS uses a primal that gives every column a value'

    def test_an_entry_whose_dims_changed_starts_as_new(self) -> None:
        """Its coordinates are not the earlier ones, so none of its statuses carry, and the rest still do."""
        scalar = yaml.safe_load("""
        variables: {x: {dims: [], bounds: {lower: 0, upper: 5}}}
        constraints: {cap: {dims: [], expression: x <= 3}}
        objective: {sense: maximize, expression: x}
        """)
        indexed = yaml.safe_load("""
        dimensions: {i: {}}
        variables: {x: {dims: [i], bounds: {lower: 0, upper: 5}}}
        constraints: {cap: {dims: [], expression: 'sum(x, over=i) <= 3'}}
        objective: {sense: maximize, expression: 'sum(x, over=i)'}
        """)
        before = sps.solve(scalar, {}, outputs=START_BASIS_ONLY)
        with sps.solve(indexed, {'i': ['a', 'b']}, start=before) as after:
            assert after.objective == pytest.approx(3.0), 'the cap binds however the sum is split'


def _at_the_root(solver_name: str, **solve: Any) -> Result:
    return sps.solve(*KNAPSACK.inputs, solver_name=solver_name, solver_options=ROOT_ONLY[solver_name], **solve)


def _values(shape: str, solver_name: str, tmp_path: Path) -> dict[str, Any]:
    """``start=`` as *shape*: none at all, an earlier answer, one number, or ``TWO_IN`` as a parameter's source."""
    if shape == 'nothing':
        return {}
    if shape == 'an-earlier-answer':
        return {'start': sps.solve(*KNAPSACK.inputs, solver_name=solver_name)}
    table = pl.DataFrame({'item': list(TWO_IN), 'value': list(TWO_IN.values())})
    if shape == 'parquet':
        table.write_parquet(tmp_path / 'take.parquet')
        take: Any = str(tmp_path / 'take.parquet')
    elif shape == 'pandas':
        pytest.importorskip('pandas')
        pytest.importorskip('pyarrow')
        take = table.to_pandas()
    else:
        take = {'polars': table, 'mapping': TWO_IN, 'sequence': list(TWO_IN.values()), 'one-number': 0.0}[shape]
    return {'start': {'primal': {'take': take}}}


class TestAMixedIntegerModelStartsFromValues:
    @pytest.mark.parametrize(
        ('shape', 'objective'),
        [
            pytest.param('nothing', None, id='nothing-the-control'),
            *(pytest.param(shape, 10.0, id=shape) for shape in ('polars', 'pandas', 'parquet', 'mapping', 'sequence')),
            pytest.param('one-number', 0.0, id='one-number-starts-every-coordinate'),
            pytest.param('an-earlier-answer', 56.0, id='an-earlier-answer-at-its-optimum'),
        ],
    )
    def test_a_root_solve_returns_the_values_it_starts_from(self, solver_name, shape, objective, tmp_path) -> None:
        """With heuristics off the root finds nothing of its own, so a start in any shape a source takes is the incumbent."""
        answer = _at_the_root(solver_name, **_values(shape, solver_name, tmp_path))
        if objective is None:
            assert not answer.has_primal, 'with heuristics off, no incumbent is found at the root'
        else:
            assert answer.objective == pytest.approx(objective), 'the start is the incumbent'

    def test_a_partial_start_is_completed_by_the_solver(self, solver_name: str) -> None:
        answer = _at_the_root(solver_name, start={'primal': {'take': START_TWO_ITEMS}})
        taken = answer.primal('take').filter(pl.col('item').is_in(['item1', 'item2']))['value']
        assert taken.to_list() == pytest.approx([1.0, 1.0]), 'the items the start names stay in'
        assert answer.objective >= 10.0, 'the solver fills in the items the start leaves out'


#: The knapsack's one row, not binding.
FITS = pl.DataFrame({'value': ['basic']})

#: What each sink does with a start of values for an LP, complete and partial: each sink's ``lp_values``.
LP_VALUES = {
    'highs': {'complete': 'used', 'partial': 'no_gain'},
    'gurobi': {'complete': 'no_gain', 'partial': 'no_gain'},
    'xpress': {'complete': 'no_gain', 'partial': 'refused'},
}

INPUTS = {'dispatch': (BUSY_DISPATCH.spec, start_snapshots(40)), 'knapsack': KNAPSACK.inputs}


def _through(caller: str, start: dict[str, Any]) -> None:
    """A start of half the values for the dispatch LP, given to ``Model.solve``, ``solve`` or ``solve_over``."""
    if caller == 'model-solve':
        with sps.build(*INPUTS['dispatch']) as model:
            model.solve(start=start)
    elif caller == 'solve':
        sps.solve(*INPUTS['dispatch'], start=start)
    else:
        sps.solve_over(*INPUTS['dispatch'], sps.EachWindow('snapshot', horizon=40, lookahead=0), start=start)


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
            pytest.param({'primal': {'take': [1.0, 0.0]}}, '2 values against 12', id='a-sequence-of-the-wrong-length'),
            pytest.param('prev', "takes 'previous' as a word, and not 'prev'", id='a-word-that-is-not-previous'),
        ],
    )
    def test_a_start_that_cannot_start_the_model_is_refused(self, start: Any, match: str) -> None:
        with pytest.raises(SpecsolveError, match=match):
            sps.solve(*KNAPSACK.inputs, start=start)

    @pytest.mark.parametrize(
        ('answered', 'outputs', 'kept', 'target', 'match'),
        [
            pytest.param(
                'knapsack', START_BASIS_ONLY, 'live', 'dispatch', 'no value at any', id='a-mip-answer-on-an-lp'
            ),
            pytest.param('dispatch', (), 'live', 'knapsack', 'no value at any', id='an-lp-answer-on-a-mip'),
            pytest.param('dispatch', (), 'disk', 'knapsack', 'no value at any', id='an-answer-off-disk'),
            pytest.param('dispatch', START_BASIS_ONLY, 'closed', 'dispatch', 'closed', id='a-closed-answer'),
        ],
    )
    def test_an_answer_that_starts_nothing_is_refused_before_the_solver_loads(
        self, answered, outputs, kept, target, match, tmp_path, monkeypatch
    ) -> None:
        """Names that match no variable would start nothing, a mistake rather than a hint, and no mark makes them one."""
        before = sps.solve(*INPUTS[answered], outputs=outputs, archive=tmp_path / 'answer' if kept == 'disk' else None)
        if kept == 'disk':
            before = sps.read_archive(tmp_path / 'answer')
        if kept == 'closed':
            before.close()
        monkeypatch.setattr(sinks, 'loaded', lambda *_: pytest.fail('the solver loaded before the refusal'))
        with pytest.raises(SpecsolveError, match=match):
            sps.solve(*INPUTS[target], start=before)

    @pytest.mark.parametrize('last', [pytest.param(True, id='the-last-answer'), pytest.param(False, id='an-older-one')])
    def test_a_start_from_an_answer_with_no_values_is_refused(self, last):
        """An infeasible answer gives nothing to start from, whether or not it is the model's last."""
        with sps.build(*BUSY_DISPATCH.inputs) as model:
            infeasible = model.update({'load': busy_sources()['load'].with_columns(pl.col('value') * 100)}).solve()
            assert not infeasible.has_primal, 'a load past every generator leaves no values'
            if not last:
                model.solve()
            with pytest.raises(NoSolutionError):
                model.solve(start=infeasible)

    @pytest.mark.parametrize('caller', ['model-solve', 'solve', 'solve-over'])
    def test_the_warning_of_a_start_with_no_gain_names_the_callers_line(self, caller: str) -> None:
        primal = sps.solve(*INPUTS['dispatch']).primal('p')
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            _through(caller, {'primal': {'p': primal.head(primal.height // 2)}})
        warned = [w for w in caught if issubclass(w.category, SpecsolveWarning) and 'no gain' in str(w.message)]
        assert [w.filename for w in warned] == [__file__], 'one warning, attributed to this file rather than specsolve'

    @pytest.mark.parametrize('given', ['complete', 'partial'])
    def test_a_start_of_values_for_an_lp_is_used_warned_of_or_refused_as_its_sink_says(
        self, solver_name: str, given: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        before = sps.solve(*INPUTS['dispatch'], solver_name=solver_name)
        primal = before.primal('p')
        start = {'primal': {'p': primal if given == 'complete' else primal.head(primal.height // 2)}}
        expected = LP_VALUES[solver_name][given]
        assert sinks.solver(solver_name).lp_values[given] == expected, 'the sink declares what this test observes'
        if expected == 'refused':
            monkeypatch.setattr(sinks, 'loaded', lambda *_: pytest.fail('the solver loaded before the refusal'))
            with pytest.raises(SpecsolveError, match='leave a column out'):
                sps.solve(*INPUTS['dispatch'], solver_name=solver_name, start=start)
            return
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            after = sps.solve(*INPUTS['dispatch'], solver_name=solver_name, start=start)
        warned = [w for w in caught if issubclass(w.category, SpecsolveWarning) and 'no gain' in str(w.message)]
        assert bool(warned) == (expected == 'no_gain'), 'the solve warns exactly where no gain is known'
        assert after.objective == pytest.approx(before.objective), 'the sink took the values and still solved'


def _carried(solver_name: str, spec: dict[str, Any], given: dict[str, Any]) -> Any:
    """One solve of *spec* in a session closed behind it: its answer, and what it leaves, a basis or else the incumbent."""
    tables = _tables(spec, given)
    with SOLVERS[solver_name](tables) as session:
        answer = session.run(tables, basis=True)
        iterations = SIMPLEX_ITERATIONS[solver_name](session)
    return answer, iterations, answer.basis if answer.basis is not None else answer.primal.to_numpy()


def _start(session: Any, carried: Any) -> None:
    session.start_from_basis(carried) if isinstance(carried, Basis) else session.start_from_values(carried)


class _Refusing:
    """A HiGHS handle refusing the named hint call, since nothing reachable from the tables makes the real one refuse."""

    def __init__(self, handle: Any, call: str) -> None:
        self._handle = handle
        self._call = call

    def __getattr__(self, name: str) -> Any:
        if name == self._call:
            import highspy

            return lambda *hint: highspy.HighsStatus.kError
        return getattr(self._handle, name)


def _sink_tables(lb: list[float], ub: list[float], senses: list[str]) -> Any:
    """The two projections [`seated`][] reads, and nothing else."""
    return SimpleNamespace(
        dense_columns=lambda _: SimpleNamespace(lb=np.asarray(lb), ub=np.asarray(ub)),
        dense_rows=lambda _: SimpleNamespace(sense=np.asarray([SENSE_CODES[s] for s in senses], dtype=np.int64)),
    )


INF = np.inf


class TestWhatASinkIsStartedFrom:
    @pytest.mark.parametrize('model', [pytest.param(BUSY_DISPATCH, id='an-lp'), pytest.param(KNAPSACK, id='a-mip')])
    def test_what_one_session_leaves_starts_a_fresh_one_at_the_same_answer(self, solver_name, model):
        """An LP leaves a basis that starts at the optimum; no valid basis survives a MIP, and the incumbent crosses."""
        tables = _tables(*model.inputs)
        cold, iterations, carried = _carried(solver_name, *model.inputs)
        assert isinstance(carried, Basis) is (model is BUSY_DISPATCH), 'a solved MIP leaves no valid basis'
        with SOLVERS[solver_name](tables) as fresh:
            _start(fresh, carried)
            warm = fresh.run(tables)
            assert warm.objective == pytest.approx(cold.objective), 'a carry moves the route, never the answer'
            if model is BUSY_DISPATCH:
                assert iterations > 0, 'the model must make the simplex work, or warmth would be unobservable'
                assert SIMPLEX_ITERATIONS[solver_name](fresh) == 0, 'a carried basis starts at the optimum'
                assert warm.primal.to_list() == pytest.approx(cold.primal.to_list()), 'and at the same vertex'

    @pytest.mark.parametrize(
        ('spec', 'given', 'other'),
        [
            pytest.param(
                *BUSY_DISPATCH.inputs,
                (BUSY_DISPATCH.spec, busy_sources(BUSY_SNAPSHOTS, BUSY_GENERATORS[:5])),
                id='a column short',
            ),
            pytest.param(*BUSY_DISPATCH.inputs, BUSY_DISPATCH_CAPPED.inputs, id='rows extra under the same columns'),
            pytest.param(*KNAPSACK.inputs, (KNAPSACK.spec, knapsack_sources(ITEMS[:8])), id='an incumbent for others'),
        ],
    )
    def test_a_start_for_a_differently_shaped_model_is_refused(self, solver_name, spec, given, other):
        """A basis and an incumbent are positional, so a wrong span is a start about a different model."""
        *_, carried = _carried(solver_name, spec, given)
        with SOLVERS[solver_name](_tables(*other)) as session, pytest.raises(SpecsolveError, match='carries'):
            _start(session, carried)

    @pytest.mark.parametrize(
        ('model', 'call'),
        [
            pytest.param(BUSY_DISPATCH, 'setBasis', id='a basis'),
            pytest.param(KNAPSACK, 'setSolution', id='an incumbent'),
        ],
    )
    def test_a_hint_the_solver_refuses_is_loud_not_a_silent_cold_start(self, model, call):
        """The `_took` guard: a refused hint raises instead of solving cold."""
        *_, carried = _carried('highs', *model.inputs)
        with Highs(_tables(*model.inputs)) as session:
            session._handle = _Refusing(session._handle, call)
            with pytest.raises(SpecsolveError, match='refused'):
                _start(session, carried)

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
        assert BASIS_STATUSES[code] == expected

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
        counted = _counted(np.asarray(columns, dtype=np.int8), np.asarray(rows, dtype=np.int8))
        assert ([*counted[0]], [*counted[1]]) == expected, (
            'a surplus leaves from the columns, a shortfall enters as rows'
        )


class TestWhatAReSolveBeginsFrom:
    @pytest.mark.parametrize('carried', [pytest.param(False, id='start-none'), pytest.param(True, id='the-default')])
    def test_a_re_solve_keeps_the_solver_and_forgets_or_carries_on(self, solver_name, carried, monkeypatch):
        """``start=None`` forgets the work and repeats it; the default carries on where the last solve ended."""
        with sps.build(*BUSY_DISPATCH.inputs) as model:
            first = model.solve(solver_name=solver_name)
            scratch = SIMPLEX_ITERATIONS[solver_name](model._solver)
            assert scratch > 0, 'the model must make the simplex work, or none of this is observable'
            matched = _matched(monkeypatch)
            again = (
                model.solve(solver_name=solver_name) if carried else model.solve(solver_name=solver_name, start=None)
            )
            iterations = SIMPLEX_ITERATIONS[solver_name](model._solver)
            assert iterations < scratch if carried else iterations == scratch, 'carried on, or repeated in full'
            assert model.metrics().solver_instances == 1, 'the loaded solver is kept'
            assert not matched, 'the solver still holds the answer, so nothing is laid onto the build'
            assert again.objective == pytest.approx(first.objective), 'a start moves the route, never the answer'

    @pytest.mark.parametrize(
        ('given', 'matches'),
        [
            pytest.param('the-last-answer', ['matched_basis'], id='the-last-answer-is-matched'),
            pytest.param('an-older-answer', ['matched_basis'], id='an-older-answer-is-matched'),
            pytest.param('nothing-after-a-reload', [], id='the-default-after-an-update-reloads-matches-nothing'),
        ],
    )
    def test_an_answer_given_is_laid_onto_the_build_by_coordinate(self, given, matches, monkeypatch):
        """Even the model's last answer is matched, and a snapshot fewer leaves no solver to carry on in."""
        with sps.build(*BUSY_DISPATCH.inputs) as model:
            answer = model.solve(outputs={'basis'})
            if given == 'an-older-answer':
                model.solve()
            if given == 'nothing-after-a-reload':
                model.update(busy_sources(BUSY_SNAPSHOTS[:-1]))
            matched = _matched(monkeypatch)
            again = model.solve() if given == 'nothing-after-a-reload' else model.solve(start=answer)
            assert again.has_primal
            assert model.metrics().solver_instances == (2 if given == 'nothing-after-a-reload' else 1), 'reloaded?'
        assert matched == matches, 'an answer starts the solve from its basis, and the default reads nothing'


class TestTheStartOfASweep:
    @pytest.mark.parametrize(
        ('given', 'how'),
        [
            pytest.param('a-sweep', None, id='its-slice-of-an-earlier-sweep-serial'),
            pytest.param('a-sweep', 'threads', id='its-slice-of-an-earlier-sweep-threads'),
            pytest.param('a-sweep', 'processes', id='its-slice-of-an-earlier-sweep-processes'),
            pytest.param('an-answer', None, id='one-answer-starts-every-slice'),
        ],
    )
    def test_each_slice_stopped_at_its_root_returns_its_start(self, given: str, how: str | None) -> None:
        if given == 'a-sweep':
            start = sps.solve_over(KNAPSACK.spec, START_DRAWS, START_BY_DRAW)
            expected = start.records['objective'].to_list()
        else:
            start = sps.solve(*KNAPSACK.inputs)
            expected = [start.objective] * 2
        with _pool(how) as pool:
            sweep = sps.solve_over(
                KNAPSACK.spec,
                START_DRAWS,
                START_BY_DRAW,
                solver_options=ROOT_ONLY['highs'],
                start=start,
                executor=pool,
            )
        assert sweep.records['objective'].to_list() == pytest.approx(expected), 'each slice returns its start'

    @pytest.mark.parametrize(
        ('given', 'method'),
        [
            pytest.param('basis', 'start_from_basis', id='the-same-window-of-an-earlier-sweep'),
            pytest.param('archived', 'start_from_values', id='an-archived-sweep-of-windows'),
            pytest.param('tables', 'start_from_values', id='a-table-over-the-hours-each-window-covers'),
        ],
    )
    def test_each_window_starts_from_the_hours_it_covers(self, given, method, tmp_path, monkeypatch) -> None:
        """A window's table is over the dimension's labels, so it is cut like any other; the answer is all a window needs."""
        earlier = sps.solve_over(
            WINDOW,
            span_sources(),
            WINDOW_AXIS,
            outputs=START_BASIS_ONLY if given == 'basis' else (),
            archive=tmp_path / 'run.zip' if given == 'archived' else None,
        )
        start: Any = earlier
        if given == 'archived':
            start = sps.read_archive(tmp_path / 'run.zip')
            assert isinstance(start, sps.types.Sweep)
        if given == 'tables':
            start = {'primal': {name: earlier.primal(name) for name in WINDOW['variables']}}
        started = _spied(monkeypatch, method)
        again = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, start=start)
        assert len(started) == len(earlier.keys), 'every window is started'
        if method == 'start_from_values':
            assert all(not np.isnan(values).any() for values in started), 'a value for every hour a window covers'
        assert again.records['objective'].to_list() == pytest.approx(earlier.records['objective'].to_list()), (
            'a start moves the route, never the optimum'
        )

    def test_a_table_covering_one_window_starts_that_window_and_says_which_start_from_nothing(self) -> None:
        earlier = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS)
        first = earlier.primal('soc', per_window=True).filter(pl.col('snapshot_start') == 0).drop('snapshot_start')
        with (
            pytest.warns(SpecsolveWarning, match='a partial start of values for an LP'),
            pytest.warns(SpecsolveWarning, match=r'start= gives the slices \[4, 8\] no row'),
        ):
            again = sps.solve_over(WINDOW, span_sources(), WINDOW_AXIS, start={'primal': {'soc': first}})
        assert again.records['has_primal'].all(), 'a start changes how a slice gets to its optimum, never whether'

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


class TestStartPrevious:
    """`start='previous'`: each slice carries on from the one before it."""

    @pytest.mark.parametrize(
        ('spec', 'sources', 'axis'),
        [
            pytest.param(DISPATCH_SPEC, scenario_sources(), SCENARIOS, id='scenarios'),
            pytest.param(WINDOW, span_sources(), WINDOW_AXIS, id='windows-of-one-length'),
        ],
    )
    def test_each_slice_carries_on_from_the_one_before_it_unless_start_is_none(
        self, spec, sources, axis, monkeypatch, tmp_path
    ) -> None:
        forgotten = _spied(monkeypatch, 'forget')
        cold = sps.solve_over(spec, sources, axis, start=None)
        assert len(forgotten) == len(cold.keys) - 1, 'under start=None every slice after the first forgets the work'
        forgotten.clear()
        chained = sps.solve_over(spec, sources, axis, archive=tmp_path)
        assert not [path.name for path in (tmp_path / 'answer').iterdir() if path.name.endswith('_basis')], (
            'no basis is read to chain the slices, so none is archived'
        )
        assert not forgotten, 'by default every slice after the first carries on in the solver the one before left'
        assert chained.records['objective'].to_list() == pytest.approx(cold.records['objective'].to_list()), (
            'a start moves the route, never the optimum'
        )
        with pytest.raises(SpecsolveError, match=r"outputs=\{'basis'\}"):
            chained.variable_basis('p')

    @pytest.mark.parametrize(
        ('spec', 'sources', 'axis', 'how', 'solves'),
        [
            pytest.param(
                KNAPSACK.spec,
                start_knapsack_draws(a=20.0, b=EMPTY_HANDED, c=20.0),
                START_BY_DRAW,
                None,
                [True, False, True],
                id='after-a-slice-that-left-no-values',
            ),
            pytest.param(DISPATCH_SPEC, scenario_sources(), SCENARIOS, 'threads', [True] * 3, id='under-an-executor'),
        ],
    )
    def test_a_slice_with_nothing_to_carry_on_from_still_solves(self, spec, sources, axis, how, solves, monkeypatch):
        """The middle draw cannot be packed and the next solves on the solver it left; an executor builds each slice."""
        warmed = _spied(monkeypatch, 'start_from_basis')
        with _pool(how) as pool:
            sweep = sps.solve_over(spec, sources, axis, executor=pool)
        assert sweep.records['has_primal'].to_list() == solves, 'every slice that can be solved is'
        assert not warmed, 'no slice is warmed from another'

    @pytest.mark.parametrize(
        ('start', 'match'),
        [
            pytest.param({'primal': {'tkae': START_TWO_ITEMS}}, "unknown variable 'tkae'", id='a-table-solve-refuses'),
            pytest.param('prev', "takes 'previous' as a word, and not 'prev'", id='another-word'),
        ],
    )
    def test_a_start_refused_stops_the_sweep_before_a_slice_is_built(self, monkeypatch, start, match) -> None:
        from specsolve._sweep import solve_over as driver

        monkeypatch.setattr(driver, 'build', lambda *_: pytest.fail('a slice was built before the refusal'))
        with pytest.raises(SpecsolveError, match=match):
            sps.solve_over(KNAPSACK.spec, START_DRAWS, START_BY_DRAW, start=start)
