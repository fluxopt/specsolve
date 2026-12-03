"""``outputs=``: an answer carries the primal, the duals and the declared expressions, and the rest only on request.

One rule for every verb and every shape an answer takes, each refusing the rest with a message naming the rewrite.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import polars as pl
import pytest

import specsolve as sps
from tests.fixtures import DISPATCH_SPEC
from tests.models import (
    DISPATCH,
    NO_OUTPUTS,
    OUTPUTS_RESULTS,
    OUTPUTS_SCENARIO,
    OUTPUTS_SWEEPS,
    WINDOW,
    WINDOW_AXIS,
    scenario_sources,
    span_sources,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from specsolve.types import Output

ACTIVITY: frozenset[Output] = frozenset({'activity'})
LOAD = DISPATCH.sources['load']['value'].to_list()


# ---------------------------------------------------------------------------
# the request
# ---------------------------------------------------------------------------


VERBS = [
    pytest.param(lambda outputs: sps.solve(*DISPATCH.inputs, outputs=outputs), id='solve'),
    pytest.param(lambda outputs: sps.build(*DISPATCH.inputs).solve(outputs=outputs), id='model-solve'),
    pytest.param(
        lambda outputs: sps.solve_over(DISPATCH_SPEC, scenario_sources(), OUTPUTS_SCENARIO, outputs=outputs), id='sweep'
    ),
]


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


class TestEveryShapeAnAnswerTakes:
    @pytest.mark.parametrize('answered', OUTPUTS_RESULTS)
    def test_a_result_carries_the_activity_it_was_asked_for(self, answered, tmp_path: Path) -> None:
        """``balance`` is an equality, so its activity is the load it meets."""
        answer = answered(ACTIVITY, tmp_path)
        assert answer.activity('balance')['value'].to_list() == pytest.approx(LOAD), (
            'one row per snapshot, in label order'
        )

    @pytest.mark.parametrize('answered', OUTPUTS_RESULTS)
    def test_the_bridges_read_an_output_through_its_reader(self, answered, tmp_path: Path) -> None:
        pytest.importorskip('pandas', reason='specsolve does not install pandas, and the floors environment has none')
        answer = answered(ACTIVITY, tmp_path)
        assert answer.to_pandas('balance', kind='activity')['value'].tolist() == pytest.approx(LOAD), (
            'the bridges read an output through the same reader'
        )

    @pytest.mark.parametrize('answered', OUTPUTS_SWEEPS)
    def test_a_sweep_carries_the_activity_it_was_asked_for(self, answered, tmp_path: Path) -> None:
        answer = answered(ACTIVITY, tmp_path)
        for scenario, table in answer.activity('balance').partition_by('scenario', as_dict=True).items():
            loads = scenario_sources()['load'].filter(pl.col('scenario') == scenario[0]).sort('snapshot')
            assert table.sort('snapshot')['value'].to_list() == pytest.approx(loads['value'].to_list()), (
                f'the activity of slice {scenario[0]!r} is its own load'
            )
        assert answer.scan('balance', kind='activity').collect().height == 12, 'three scenarios of four snapshots'

    @pytest.mark.parametrize('answered', [*OUTPUTS_RESULTS, *OUTPUTS_SWEEPS])
    def test_an_answer_not_asked_for_an_output_writes_none(self, answered, tmp_path: Path) -> None:
        """The default answer stays the size it was asked to be."""
        answered(NO_OUTPUTS, tmp_path)
        assert not list(tmp_path.rglob('activity')), 'no activity directory anywhere an answer was written'


class TestOnDisk:
    @pytest.mark.parametrize('outputs', [pytest.param(NO_OUTPUTS, id='none'), pytest.param(ACTIVITY, id='activity')])
    @pytest.mark.parametrize(
        'written',
        [
            pytest.param(lambda outputs, at: sps.solve(*DISPATCH.inputs, outputs=outputs, archive=at), id='result'),
            pytest.param(
                lambda outputs, at: sps.solve_over(
                    DISPATCH_SPEC, scenario_sources(), OUTPUTS_SCENARIO, outputs=outputs, archive=at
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
        sps.solve_over(DISPATCH_SPEC, scenario_sources(), OUTPUTS_SCENARIO, archive=at)
        with pytest.raises(
            sps.errors.SpecsolveError, match=r"outputs=\[\], and this run asks for outputs=\['activity'\]"
        ):
            sps.solve_over(DISPATCH_SPEC, scenario_sources(), OUTPUTS_SCENARIO, archive=at, outputs=ACTIVITY)

    def test_an_archive_solved_with_the_same_outputs_resumes(self, tmp_path: Path) -> None:
        at = tmp_path / 'run'
        first = sps.solve_over(DISPATCH_SPEC, scenario_sources(), OUTPUTS_SCENARIO, archive=at, outputs=ACTIVITY)
        again = sps.solve_over(DISPATCH_SPEC, scenario_sources(), OUTPUTS_SCENARIO, archive=at, outputs=ACTIVITY)
        assert again.activity('balance').equals(first.activity('balance'))


class TestWindows:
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
