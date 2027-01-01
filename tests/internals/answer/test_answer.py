"""The answer, a topic to a class: ``outputs=``, the basis, and the types every reader agrees on."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve._answer import ENTRIES, NO_BASIS, OUTPUT_KINDS, OUTPUTS
from specsolve._answer.layout import write_whole
from specsolve._sinks import SOLVERS
from specsolve._sinks.highs import Highs
from specsolve.errors import SpecsolveError
from tests.helpers import sweep_shapes
from tests.models import (
    BASIS_ONLY,
    DISPATCH,
    DISPATCH_SPEC,
    OUTPUTS_SCENARIO,
    SCENARIO_DISPATCH,
    VERTEX,
    WINDOW,
    WINDOW_AXIS,
    one_scenario,
    scenario_sources,
    span_sources,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from specsolve.types import Output, Result, Sweep


NO_OUTPUTS: frozenset[Output] = frozenset()

EVERY: frozenset[Output] = frozenset(OUTPUTS)


def _answered_live(outputs: frozenset[Output], tmp_path: Path) -> Result:
    return sps.solve(*DISPATCH.inputs, outputs=outputs)


def _answered_scanned(outputs: frozenset[Output], tmp_path: Path) -> Result:
    sps.solve(*DISPATCH.inputs, outputs=outputs, archive=tmp_path / 'run')
    return sps.scan_archive(tmp_path / 'run')


def _answered_archived(outputs: frozenset[Output], tmp_path: Path) -> Result:
    sps.solve(*DISPATCH.inputs, outputs=outputs, archive=tmp_path / 'run.zip')
    return sps.read_archive(tmp_path / 'run.zip')


def _answered_by_a_sweep(shape: Callable[..., Sweep]) -> Callable[[frozenset[Output], Path], Sweep]:
    return lambda outputs, tmp_path: shape(
        tmp_path, SCENARIO_DISPATCH, scenario_sources(), OUTPUTS_SCENARIO, outputs=outputs
    )


#: Every shape one solve's answer takes, as ``answered(outputs, tmp_path)``: live, scanned or archived.
RESULTS = [
    pytest.param(_answered_live, id='result'),
    pytest.param(_answered_scanned, id='scanned-result'),
    pytest.param(_answered_archived, id='archived-result'),
]
#: Every shape a sweep's answer takes, as ``answered(outputs, tmp_path)``.
SWEEPS = [pytest.param(_answered_by_a_sweep(p.values[0]), id=f'{p.id}-sweep') for p in sweep_shapes()]
#: Every shape an answer takes, as ``answered(outputs, tmp_path)``: a result live, scanned or archived, and each sweep.
ANSWERED = [*RESULTS, *SWEEPS]
ACTIVITY: frozenset[Output] = frozenset({'activity'})
LOAD = DISPATCH.sources['load']['value'].to_list()

#: An entry of the dispatch model for each kind of table an output carries: its one constraint, or its one variable.
ENTRY = {kind: 'balance' if carried.per == 'constraint' else 'p' for kind, carried in OUTPUT_KINDS.items()}
OUTPUT_KIND_PARAMS = [pytest.param(kind, id=kind.replace('_', '-')) for kind in OUTPUT_KINDS]

#: Each sink's own way to an LP answer that is not a vertex. HiGHS's presolve
#: solves this model outright and then reports its status as unknown.
NO_CROSSOVER = {
    'highs': {'solver': 'ipm', 'run_crossover': 'off', 'presolve': 'off'},
    'gurobi': {'Method': 2, 'Crossover': 0},
    'xpress': {'lpflags': 4, 'crossover': 0},
}


# --- basis ---


#: ``VERTEX`` with an integer column, so its solve ends on no basis.
INTEGRAL = {'variables': {'u': {'domain': 'integer'}}}


# --- outputs ---


VERBS = [
    pytest.param(lambda outputs: sps.solve(*DISPATCH.inputs, outputs=outputs), id='solve'),
    pytest.param(lambda outputs: sps.build(*DISPATCH.inputs).solve(outputs=outputs), id='model-solve'),
    pytest.param(
        lambda outputs: sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), OUTPUTS_SCENARIO, outputs=outputs),
        id='sweep',
    ),
]


def _clear_of_ties(sources: dict[str, object]) -> dict[str, object]:
    """*sources* with every load half a unit higher, so no scenario has two bases to end on."""
    return sources | {'load': sources['load'].with_columns(pl.col('value') + 0.5)}


@pytest.fixture(scope='module')
def alone() -> dict[str, Result]:
    """Each scenario solved by a spec with no scenario, so nothing reaches it from another slice."""
    return {
        key: sps.solve(DISPATCH_SPEC, _clear_of_ties(one_scenario(key)), outputs=EVERY)
        for key in ('low', 'mid', 'high')
    }


@pytest.fixture(scope='module', params=ANSWERED)
def unasked(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Result | Sweep:
    """Each shape of answer solved once with no outputs, for every refused read of it to share."""
    return request.param(NO_OUTPUTS, tmp_path_factory.mktemp('unasked'))


# --- warehouse ---


class TestContract:
    class TestTheBasisOfOneSolve:
        @pytest.mark.parametrize(
            ('solver', 'change', 'options'),
            [
                pytest.param('highs', INTEGRAL, None, id='mixed-integer'),
                pytest.param('gurobi', INTEGRAL, None, id='gurobi-mixed-integer'),
                pytest.param('xpress', INTEGRAL, None, id='xpress-mixed-integer'),
                *(
                    pytest.param(s, {}, NO_CROSSOVER[s], id=f'interior-point-without-crossover-{s}')
                    for s in NO_CROSSOVER
                ),
            ],
        )
        def test_a_solve_that_ended_on_no_basis_says_why(self, solver: str, change: dict, options: dict | None) -> None:
            if not SOLVERS[solver].is_available():
                pytest.skip(f'{solver} is not installed here')
            with (
                sps.solve(
                    override(VERTEX.spec, [change]), {}, solver_name=solver, solver_options=options, outputs=BASIS_ONLY
                ) as answer,
                pytest.raises(SpecsolveError, match=NO_BASIS[:40]),
            ):
                answer.variable_basis('x')

        def test_a_model_with_a_quadratic_constraint_ends_on_no_basis(self) -> None:
            """Gurobi solves one by barrier, which has no crossover to a vertex for it to take."""
            pytest.importorskip('gurobipy')
            spec = override(VERTEX.spec, [{'constraints': {'disc': {'dims': [], 'expression': 'x*x + y*y <= 9'}}}])
            with (
                sps.solve(spec, {}, solver_name='gurobi', outputs=BASIS_ONLY) as answer,
                pytest.raises(SpecsolveError, match=NO_BASIS[:40]),
            ):
                answer.constraint_basis('cap')

        def test_a_sweep_of_slices_that_ended_on_no_basis_says_why(self) -> None:
            sweep = sps.solve_over(
                SCENARIO_DISPATCH,
                scenario_sources(),
                sps.EachLabel('scenario'),
                solver_options=NO_CROSSOVER['highs'],
                outputs=BASIS_ONLY,
            )
            with pytest.raises(SpecsolveError, match=NO_BASIS[:40]):
                sweep.variable_basis('p')

    class TestTheRequest:
        @pytest.mark.parametrize('verb', VERBS)
        @pytest.mark.parametrize(
            ('outputs', 'refusal'),
            [
                pytest.param('activity', 'one string', id='a-bare-string'),
                pytest.param({'activty'}, "'activty'", id='a-misspelled-output'),
                pytest.param({'primal'}, 'carried always', id='a-core-kind'),
            ],
        )
        def test_a_request_that_names_no_output_is_refused(
            self, verb: Callable[[object], object], outputs, refusal: str
        ) -> None:
            with pytest.raises(sps.errors.SpecsolveError, match=refusal):
                verb(outputs)

        @pytest.mark.parametrize(
            'verb',
            [
                pytest.param(lambda outputs: sps.solve(*DISPATCH.inputs, outputs=outputs), id='solve'),
                pytest.param(
                    lambda outputs: sps.solve_over(
                        SCENARIO_DISPATCH, scenario_sources(), OUTPUTS_SCENARIO, outputs=outputs
                    ),
                    id='sweep',
                ),
            ],
        )
        @pytest.mark.parametrize(
            ('outputs', 'refusal'),
            [
                pytest.param('activity', 'one string', id='a-bare-string'),
                pytest.param({'activty'}, "'activty'", id='a-misspelled-output'),
                pytest.param({'primal'}, 'carried always', id='a-core-kind'),
            ],
        )
        def test_a_request_that_names_no_output_is_refused_before_anything_is_built(
            self, monkeypatch: pytest.MonkeyPatch, verb: Callable[[object], object], outputs: object, refusal: str
        ) -> None:
            """A typo costs nothing: the refusal comes before the first model, not after the solve."""
            assert {carried.output for carried in OUTPUT_KINDS.values()} == set(OUTPUTS), 'every output has a kind'

            def built(*args: object, **kwargs: object) -> None:
                raise AssertionError('a model was built for a request that names no output')

            monkeypatch.setattr('specsolve._api.build', built)
            monkeypatch.setattr('specsolve._sweep.solve_over.build', built)
            with pytest.raises(sps.errors.SpecsolveError, match=refusal):
                verb(outputs)

    class TestEveryShapeAnAnswerTakes:
        @pytest.mark.parametrize('kind', OUTPUT_KIND_PARAMS)
        @pytest.mark.parametrize('swept', sweep_shapes())
        def test_a_sweep_reads_each_slice_as_that_slice_solved_alone(
            self, swept: Callable[..., Sweep], kind: str, alone: dict[str, Result], tmp_path: Path
        ) -> None:
            """Every output of every slice, whichever way the sweep ran and wherever its answer is read or scanned from."""
            sweep = swept(
                tmp_path, SCENARIO_DISPATCH, _clear_of_ties(scenario_sources()), OUTPUTS_SCENARIO, outputs=EVERY
            )
            read = getattr(sweep, kind)(ENTRY[kind])
            slices = read.partition_by('scenario', as_dict=True, include_key=False)
            assert {key for (key,) in slices} == set(alone), 'the sweep reads every scenario and no other'
            for (key,), table in slices.items():
                expected = getattr(alone[key], kind)(ENTRY[kind])
                rows = sorted(set(expected.columns) - {'value'})
                mine, theirs = (answer.select(sorted(answer.columns)).sort(rows) for answer in (table, expected))
                assert mine.schema == theirs.schema, f"{kind} of {key!r} has its own solve's columns"
                assert mine.drop('value').equals(theirs.drop('value')), f'slice {key!r} has the rows of its own solve'
                assert mine['value'].to_list() == pytest.approx(theirs['value'].to_list()), (
                    f'slice {key!r} solved alone'
                )
            keys = sorted(set(read.columns) - {'value'})
            assert sweep.scan(ENTRY[kind], kind=kind).collect().sort(keys).equals(read.sort(keys)), (
                f'a scan of {kind} collects to the read'
            )

        @pytest.mark.parametrize('kind', OUTPUT_KIND_PARAMS)
        @pytest.mark.parametrize(
            'opened', [pytest.param(sps.read_archive, id='read'), pytest.param(sps.scan_archive, id='scanned')]
        )
        def test_an_archive_holds_each_output_as_the_solve_read_it(self, opened, kind: str, tmp_path: Path) -> None:
            with sps.solve(*DISPATCH.inputs, outputs=EVERY, archive=tmp_path / 'run') as answer:
                live = getattr(answer, kind)(ENTRY[kind])
            assert getattr(opened(tmp_path / 'run'), kind)(ENTRY[kind]).equals(live), (
                f'the {kind} table read off the archive is the one the solve read'
            )

        @pytest.mark.parametrize('answered', RESULTS)
        def test_the_bridges_read_an_output_through_its_reader(self, answered, tmp_path: Path) -> None:
            pytest.importorskip(
                'pandas', reason='specsolve does not install pandas, and the floors environment has none'
            )
            answer = answered(ACTIVITY, tmp_path)
            assert answer.to_pandas('balance', kind='activity')['value'].tolist() == pytest.approx(LOAD), (
                'the bridges read an output through the same reader'
            )

        @pytest.mark.parametrize('answered', SWEEPS)
        def test_a_sweep_carries_the_activity_it_was_asked_for(self, answered, tmp_path: Path) -> None:
            answer = answered(ACTIVITY, tmp_path)
            for scenario, table in answer.activity('balance').partition_by('scenario', as_dict=True).items():
                loads = scenario_sources()['load'].filter(pl.col('scenario') == scenario[0]).sort('snapshot')
                assert table.sort('snapshot')['value'].to_list() == pytest.approx(loads['value'].to_list()), (
                    f'the activity of slice {scenario[0]!r} is its own load'
                )
            assert answer.scan('balance', kind='activity').collect().height == 12, 'three scenarios of four snapshots'

        @pytest.mark.parametrize('answered', ANSWERED)
        def test_an_answer_not_asked_for_an_output_writes_none(self, answered, tmp_path: Path) -> None:
            """The default answer stays the size it was asked to be."""
            answered(NO_OUTPUTS, tmp_path)
            assert not list(tmp_path.rglob('activity')), 'no activity directory anywhere an answer was written'

        @pytest.mark.parametrize('kind', OUTPUT_KIND_PARAMS)
        @pytest.mark.parametrize(
            'read',
            [
                pytest.param(lambda answer, kind: getattr(answer, kind)(ENTRY[kind]), id='reader'),
                pytest.param(lambda answer, kind: answer.to_pandas(ENTRY[kind], kind=kind), id='to-pandas'),
                pytest.param(lambda answer, kind: answer.to_dataset(kind=kind), id='to-dataset'),
            ],
        )
        def test_an_output_not_asked_for_is_refused_by_name(self, unasked, kind: str, read) -> None:
            """Every kind of table, read every way off every shape of answer, names the output that carries it."""
            asked = re.escape(f"Solve again with outputs={{'{OUTPUT_KINDS[kind].output}'}}")
            with pytest.raises(sps.errors.SpecsolveError, match=asked):
                read(unasked, kind)

    class TestOnDisk:
        def test_an_archive_resumes_only_with_the_outputs_it_was_solved_with(self, tmp_path: Path) -> None:
            """A slice on disk carries what it was solved with, so a resume asking for other outputs would mix two answers."""
            at = tmp_path / 'run'
            first = sps.solve_over(
                SCENARIO_DISPATCH, scenario_sources(), OUTPUTS_SCENARIO, archive=at, outputs=ACTIVITY
            )
            again = sps.solve_over(
                SCENARIO_DISPATCH, scenario_sources(), OUTPUTS_SCENARIO, archive=at, outputs=ACTIVITY
            )
            assert again.activity('balance').equals(first.activity('balance'))
            with pytest.raises(
                sps.errors.SpecsolveError,
                match=r"outputs \(holding \['activity'\], and this call asks for \[\]\) differ",
            ):
                sps.solve_over(SCENARIO_DISPATCH, scenario_sources(), OUTPUTS_SCENARIO, archive=at)

    class TestAWindowSweepStitchesEachWindowsAnswer:
        def test_a_window_sweep_stitches_the_activity_as_it_stitches_the_duals(self, tmp_path: Path) -> None:
            """A snapshot carries the activity of the window whose horizon holds it; ``per_window`` reads every window."""
            sweep = sps.solve_over(
                WINDOW,
                span_sources(12),
                replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}),
                outputs=ACTIVITY,
                archive=tmp_path / 'run',
            )
            loads = span_sources(12)['load']
            stitched = sweep.activity('balance').sort('snapshot')
            assert stitched['value'].to_list() == pytest.approx(loads['value'].to_list()), (
                'an equality balance, so each snapshot carries its own load'
            )
            archive = sps.read_archive(tmp_path / 'run')
            assert isinstance(archive, sps.types.Sweep)
            assert archive.activity('balance').sort('snapshot').equals(stitched)
            assert archive.activity('balance', per_window=True).equals(sweep.activity('balance', per_window=True))

    class TestTheTypesEveryReaderAgreesOn:
        def test_an_unsigned_integer_int64_cannot_hold_is_archived_as_it_arrived(self, tmp_path: Path) -> None:
            write_whole(pl.LazyFrame({'id': pl.Series([2**64 - 1], dtype=pl.UInt64)}), tmp_path / 'id.parquet')
            table = pl.read_parquet(tmp_path / 'id.parquet')
            assert table['id'].to_list() == [2**64 - 1], 'a UInt64 past Int64 keeps its value'


class TestRefusals:
    class TestTheBasisOfOneSolve:
        @pytest.mark.parametrize('side', ['columns', 'rows'])
        def test_a_basis_that_does_not_span_the_model_is_refused(
            self, monkeypatch: pytest.MonkeyPatch, side: str
        ) -> None:
            """A basis is positional, as a primal is, so one a member reads short is a different model's."""

            class Crooked(Highs):
                def _solution(self, tables, *, dual, basis):
                    read = super()._solution(tables, dual=dual, basis=basis)
                    if side == 'columns':
                        return replace(read, column_basis=read.column_basis[:-1])
                    return replace(read, row_basis=read.row_basis[:-1])

            monkeypatch.setitem(SOLVERS, 'highs', Crooked)
            which = {'columns': 'column basis values for a model with 5', 'rows': 'row basis values for a model with 4'}
            with pytest.raises(SpecsolveError, match=which[side]):
                sps.solve(*VERTEX.inputs, outputs=BASIS_ONLY)


class TestEdgeCases:
    class TestTheRequest:
        def test_every_output_carries_a_kind_and_every_kind_has_its_output(self) -> None:
            assert {carried.output for carried in OUTPUT_KINDS.values()} == set(OUTPUTS), (
                'an output that carries no kind would be asked for and hold nothing'
            )
            assert ('primal', 'dual', 'expression', *OUTPUT_KINDS) == tuple(ENTRIES), (
                'every kind but the three every solve answers with is carried by an output'
            )

    class TestEveryShapeAnAnswerTakes:
        def test_an_archive_not_asked_for_an_output_stamps_none(self, tmp_path: Path) -> None:
            """What a reader refuses as not asked for, rather than as absent."""
            sps.solve(*DISPATCH.inputs, outputs=NO_OUTPUTS, archive=tmp_path / 'none')
            stamp = json.loads((tmp_path / 'none' / 'answer' / 'format.json').read_text())
            assert stamp['outputs'] == [], 'an archive asked for no output names none'

    class TestOnDisk:
        @pytest.mark.parametrize(
            'outputs', [pytest.param(NO_OUTPUTS, id='none'), pytest.param(ACTIVITY, id='activity')]
        )
        @pytest.mark.parametrize(
            'written',
            [
                pytest.param(lambda outputs, at: sps.solve(*DISPATCH.inputs, outputs=outputs, archive=at), id='result'),
                pytest.param(
                    lambda outputs, at: sps.solve_over(
                        SCENARIO_DISPATCH, scenario_sources(), OUTPUTS_SCENARIO, outputs=outputs, archive=at
                    ),
                    id='sweep',
                ),
            ],
        )
        def test_the_stamp_names_the_outputs_the_answer_carries(
            self, written, outputs: frozenset[Output], tmp_path: Path
        ) -> None:
            written(outputs, tmp_path / 'run')
            stamp = json.loads((tmp_path / 'run' / 'answer' / 'format.json').read_text())
            assert stamp['outputs'] == sorted(outputs), 'what a reader refuses as not asked for, rather than as absent'

        def test_an_output_a_later_specsolve_wrote_is_ignored_rather_than_refused(self, tmp_path: Path) -> None:
            """A new output adds no layout bump, so this package can meet a name it has no reader for."""
            out = tmp_path / 'run'
            sps.solve(*DISPATCH.inputs, outputs=ACTIVITY, archive=out)
            stamp = json.loads((out / 'answer' / 'format.json').read_text())
            assert stamp['outputs'] == ['activity'], 'the stamp names the outputs the answer carries'
            (out / 'answer' / 'format.json').write_text(
                json.dumps({**stamp, 'outputs': ['activity', 'from_the_future']})
            )
            assert sps.read_archive(out).activity('balance')['value'].to_list() == pytest.approx(
                DISPATCH.sources['load']['value'].to_list()
            ), 'the outputs this package knows still read back'
