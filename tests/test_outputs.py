"""``outputs=``: an answer carries the primal, the duals and the declared expressions, and the rest only on request.

One rule for every verb and every shape an answer takes: a live result, one read
or scanned off its archive, and a sweep in memory, archived as it went, or read
or scanned off its archive. Each carries what the solve was asked for, and
each refuses the rest with the same message naming the rewrite.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import TYPE_CHECKING

import polars as pl
import pytest

import specsolve as sps
from specsolve._answer.outputs import OUTPUT_KINDS, OUTPUTS
from tests.conftest import SWEEP_SHAPES, sweep_shapes
from tests.fixtures import DISPATCH_SPEC
from tests.models import DISPATCH, WINDOW, WINDOW_AXIS, scenario_sources, span_sources

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from specsolve.types import Output, Result, Sweep

ACTIVITY: frozenset[Output] = frozenset({'activity'})
EVERY: frozenset[Output] = frozenset(OUTPUTS)
NONE: frozenset[Output] = frozenset()
SCENARIO = sps.EachLabel('scenario')
LOAD = DISPATCH.sources['load']['value'].to_list()

type Answer = Result | Sweep

#: An entry of the dispatch model for each kind of table an output carries: its one constraint, or its one variable.
ENTRY = {kind: 'balance' if carried.per == 'constraint' else 'p' for kind, carried in OUTPUT_KINDS.items()}
KINDS = [pytest.param(kind, id=kind.replace('_', '-')) for kind in OUTPUT_KINDS]


# ---------------------------------------------------------------------------
# the request
# ---------------------------------------------------------------------------


VERBS = [
    pytest.param(lambda outputs: sps.solve(*DISPATCH.inputs, outputs=outputs), id='solve'),
    pytest.param(lambda outputs: sps.build(*DISPATCH.inputs).solve(outputs=outputs), id='model-solve'),
    pytest.param(
        lambda outputs: sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIO, outputs=outputs), id='sweep'
    ),
]


class TestTheRequest:
    def test_every_output_carries_a_kind_and_every_kind_has_its_output(self) -> None:
        assert {carried.output for carried in OUTPUT_KINDS.values()} == set(OUTPUTS), (
            'an output that carries no kind would be asked for and hold nothing'
        )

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
        ('module', 'verb'),
        [
            pytest.param(
                'specsolve._api',
                lambda: sps.solve(*DISPATCH.inputs, outputs={'activty'}),
                id='solve-before-the-build',
            ),
            pytest.param(
                'specsolve._sweep.solve_over',
                lambda: sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIO, outputs={'activty'}),
                id='sweep-before-a-slice',
            ),
        ],
    )
    def test_a_misspelled_output_is_refused_before_anything_is_built(self, monkeypatch, module: str, verb) -> None:
        """A typo costs nothing: the refusal comes before the first model, not after the solve."""

        def built(*args: object, **kwargs: object) -> None:
            raise AssertionError('a model was built for a request that names no output')

        monkeypatch.setattr(f'{module}.build', built)
        with pytest.raises(sps.errors.SpecsolveError, match="'activty'"):
            verb()


def _live(outputs: frozenset[Output], tmp_path: Path) -> Answer:
    return sps.solve(*DISPATCH.inputs, outputs=outputs)


def _scanned(outputs: frozenset[Output], tmp_path: Path) -> Answer:
    sps.solve(*DISPATCH.inputs, outputs=outputs, archive=tmp_path / 'run')
    return sps.scan_archive(tmp_path / 'run')


def _archived(outputs: frozenset[Output], tmp_path: Path) -> Answer:
    sps.solve(*DISPATCH.inputs, outputs=outputs, archive=tmp_path / 'run.zip')
    archive = sps.read_archive(tmp_path / 'run.zip')
    assert isinstance(archive, sps.types.Result)
    return archive


def _a_sweep(shape: Callable[..., Sweep]) -> Callable[[frozenset[Output], Path], Answer]:
    return lambda outputs, tmp_path: shape(tmp_path, DISPATCH_SPEC, scenario_sources(), SCENARIO, outputs=outputs)


def _clear_of_ties() -> dict[str, object]:
    """``scenario_sources`` with every load half a unit higher, so no scenario has two bases to end on.

    As it stands ``mid`` opens on a load of exactly wind's capacity. Wind at its bound with gas at zero is one
    point with two bases, and a serial sweep, which carries on from the slice before, ends on the other one. Its
    reduced costs and its basis then differ from the slice solved alone, with nothing wrong in either.
    """
    sources = scenario_sources()
    return sources | {'load': sources['load'].with_columns(pl.col('value') + 0.5)}


@pytest.fixture(scope='module')
def alone() -> dict[str, Result]:
    """Each scenario built and solved by itself, so nothing reaches it from another slice."""
    return {
        key: sps.build_slice(DISPATCH_SPEC, _clear_of_ties(), SCENARIO, key).solve(outputs=EVERY)
        for key in ('low', 'mid', 'high')
    }


RESULTS = [
    pytest.param(_live, id='result'),
    pytest.param(_scanned, id='scanned-result'),
    pytest.param(_archived, id='archived-result'),
]
SWEEPS = [pytest.param(_a_sweep(shape), id=f'{name}-sweep') for name, shape in SWEEP_SHAPES.items()]


class TestEveryShapeAnAnswerTakes:
    @pytest.mark.parametrize('answered', RESULTS)
    def test_a_result_carries_the_activity_it_was_asked_for(self, answered, tmp_path: Path) -> None:
        """``balance`` is an equality, so its activity is the load it meets."""
        answer = answered(ACTIVITY, tmp_path)
        assert answer.activity('balance')['value'].to_list() == pytest.approx(LOAD), (
            'one row per snapshot, in label order'
        )

    @pytest.mark.parametrize('answered', RESULTS)
    def test_the_bridges_read_an_output_through_its_reader(self, answered, tmp_path: Path) -> None:
        pytest.importorskip('pandas', reason='specsolve does not install pandas, and the floors environment has none')
        answer = answered(ACTIVITY, tmp_path)
        assert answer.to_pandas('balance', kind='activity')['value'].tolist() == pytest.approx(LOAD), (
            'the bridges read an output through the same reader'
        )

    @pytest.mark.parametrize('answered', SWEEPS)
    def test_a_sweep_carries_the_activity_it_was_asked_for(self, answered, tmp_path: Path) -> None:
        """Every slice's activity, keyed by slice, as each slice's own solve reads it."""
        answer = answered(ACTIVITY, tmp_path)
        for scenario, table in answer.activity('balance').partition_by('scenario', as_dict=True).items():
            loads = scenario_sources()['load'].filter(pl.col('scenario') == scenario[0]).sort('snapshot')
            assert table.sort('snapshot')['value'].to_list() == pytest.approx(loads['value'].to_list()), (
                f'the activity of slice {scenario[0]!r} is its own load'
            )
        assert answer.scan('balance', kind='activity').collect().height == 12, 'three scenarios of four snapshots'

    @pytest.mark.parametrize('kind', KINDS)
    @pytest.mark.parametrize('swept', sweep_shapes())
    def test_a_sweep_reads_each_slice_as_that_slice_solved_alone(
        self, swept, kind: str, alone: dict[str, Result], tmp_path: Path
    ) -> None:
        """Every output of every slice, whichever way the sweep ran and wherever its answer is read from."""
        sweep = swept(tmp_path, DISPATCH_SPEC, _clear_of_ties(), SCENARIO, outputs=EVERY)
        slices = getattr(sweep, kind)(ENTRY[kind]).partition_by('scenario', as_dict=True, include_key=False)
        assert {key for (key,) in slices} == set(alone), 'the sweep reads every scenario and no other'
        for (key,), table in slices.items():
            expected = getattr(alone[key], kind)(ENTRY[kind])
            rows = sorted(set(expected.columns) - {'value'})
            mine, theirs = (answer.select(sorted(answer.columns)).sort(rows) for answer in (table, expected))
            assert mine.schema == theirs.schema, (
                f'the {kind} of slice {key!r} has the columns and dtypes of its own solve, and no other column'
            )
            assert mine.drop('value').equals(theirs.drop('value')), f'slice {key!r} has the rows of its own solve'
            assert mine['value'].to_list() == pytest.approx(theirs['value'].to_list()), (
                f'the {kind} of slice {key!r} is what that slice reads solved alone'
            )

    @pytest.mark.parametrize('kind', KINDS)
    @pytest.mark.parametrize(
        'opened', [pytest.param(sps.read_archive, id='read'), pytest.param(sps.scan_archive, id='scanned')]
    )
    def test_an_archive_holds_each_output_as_the_solve_read_it(self, opened, kind: str, tmp_path: Path) -> None:
        with sps.solve(*DISPATCH.inputs, outputs=EVERY, archive=tmp_path / 'run') as answer:
            live = getattr(answer, kind)(ENTRY[kind])
        assert getattr(opened(tmp_path / 'run'), kind)(ENTRY[kind]).equals(live), (
            f'the {kind} table read off the archive is the one the solve read'
        )

    @pytest.mark.parametrize('answered', [*RESULTS, *SWEEPS])
    @pytest.mark.parametrize('kind', KINDS)
    @pytest.mark.parametrize(
        'read',
        [
            pytest.param(lambda answer, kind: getattr(answer, kind)(ENTRY[kind]), id='reader'),
            pytest.param(lambda answer, kind: answer.to_pandas(ENTRY[kind], kind=kind), id='to-pandas'),
            pytest.param(lambda answer, kind: answer.to_dataset(kind=kind), id='to-dataset'),
        ],
    )
    def test_an_output_not_asked_for_is_refused_by_name(self, answered, kind: str, read, tmp_path: Path) -> None:
        """Every kind of table, read every way off every shape of answer, names the output that carries it."""
        answer = answered(NONE, tmp_path)
        asked = re.escape(f"Solve again with outputs={{'{OUTPUT_KINDS[kind].output}'}}")
        with pytest.raises(sps.errors.SpecsolveError, match=asked):
            read(answer, kind)

    @pytest.mark.parametrize('answered', [*RESULTS, *SWEEPS])
    def test_an_answer_not_asked_for_an_output_writes_none(self, answered, tmp_path: Path) -> None:
        """The default answer stays the size it was asked to be."""
        answered(NONE, tmp_path)
        assert not list(tmp_path.rglob('activity')), 'no activity directory anywhere an answer was written'


class TestOnDisk:
    @pytest.mark.parametrize('outputs', [pytest.param(NONE, id='none'), pytest.param(ACTIVITY, id='activity')])
    @pytest.mark.parametrize(
        'written',
        [
            pytest.param(lambda outputs, at: sps.solve(*DISPATCH.inputs, outputs=outputs, archive=at), id='result'),
            pytest.param(
                lambda outputs, at: sps.solve_over(
                    DISPATCH_SPEC, scenario_sources(), SCENARIO, outputs=outputs, archive=at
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
        (out / 'answer' / 'format.json').write_text(json.dumps({**stamp, 'outputs': ['activity', 'from_the_future']}))
        assert sps.read_archive(out).activity('balance')['value'].to_list() == pytest.approx(LOAD), (
            'the outputs this package knows still read back'
        )

    def test_an_archive_solved_with_other_outputs_is_refused_rather_than_resumed(self, tmp_path: Path) -> None:
        """A slice on disk carries what it was solved with, so a resume asking for more would mix two answers."""
        at = tmp_path / 'run'
        sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIO, archive=at)
        with pytest.raises(
            sps.errors.SpecsolveError, match=r"outputs=\[\], and this run asks for outputs=\['activity'\]"
        ):
            sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIO, archive=at, outputs=ACTIVITY)

    def test_an_archive_solved_with_the_same_outputs_resumes(self, tmp_path: Path) -> None:
        at = tmp_path / 'run'
        first = sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIO, archive=at, outputs=ACTIVITY)
        again = sps.solve_over(DISPATCH_SPEC, scenario_sources(), SCENARIO, archive=at, outputs=ACTIVITY)
        assert again.activity('balance').equals(first.activity('balance'))


class TestWindows:
    def test_a_window_sweep_stitches_the_activity_as_it_stitches_the_duals(self, tmp_path: Path) -> None:
        """Each snapshot carries the activity of the window whose horizon holds it; ``per_window`` reads every window."""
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
