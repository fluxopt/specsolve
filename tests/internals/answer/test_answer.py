"""The answer, a topic to a class: ``outputs=``, the basis, and the types every reader agrees on.

An answer carries the primal, the duals and the declared expressions, and the rest only on request; one rule for every
verb and every shape an answer takes, each refusing the rest with a message naming the rewrite.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import TYPE_CHECKING

import polars as pl
import pytest

import specsolve as sps
from specsolve._answer.outputs import NO_BASIS, OUTPUT_KINDS, OUTPUTS
from specsolve._archive_layout import _with_run
from specsolve._sinks import SOLVERS
from specsolve._sinks.highs import Highs
from specsolve.errors import SpecsolveError
from tests.conftest import sweep_shapes
from tests.fixtures import DISPATCH_SPEC
from tests.models import (
    BASIS_ONLY,
    DISPATCH,
    NO_OUTPUTS,
    OUTPUTS_RESULTS,
    OUTPUTS_SCENARIO,
    OUTPUTS_SWEEPS,
    VERTEX,
    WINDOW,
    WINDOW_AXIS,
    scenario_sources,
    span_sources,
)

if TYPE_CHECKING:
    from pathlib import Path

    from specsolve.types import Output, Result

EVERY: frozenset[Output] = frozenset(OUTPUTS)
ACTIVITY: frozenset[Output] = frozenset({'activity'})

#: An entry of the dispatch model for each kind of table an output carries: its one constraint, or its one variable.
ENTRY = {kind: 'balance' if carried.per == 'constraint' else 'p' for kind, carried in OUTPUT_KINDS.items()}
KINDS = [pytest.param(kind, id=kind.replace('_', '-')) for kind in OUTPUT_KINDS]

#: Each sink's own way to an LP answer that is not a vertex. HiGHS's presolve
#: solves this model outright and then reports its status as unknown.
NO_CROSSOVER = {
    'highs': {'solver': 'ipm', 'run_crossover': 'off', 'presolve': 'off'},
    'gurobi': {'Method': 2, 'Crossover': 0},
    'xpress': {'lpflags': 4, 'crossover': 0},
}


# --- basis ---


#: ``VERTEX`` changed so its solve ends on no basis: an integer column, and a quadratic row Gurobi solves by barrier.
INTEGRAL = {'variables': {**VERTEX.spec['variables'], 'u': {**VERTEX.spec['variables']['u'], 'domain': 'integer'}}}
DISC = {'constraints': {**VERTEX.spec['constraints'], 'disc': {'dims': [], 'expression': 'x*x + y*y <= 9'}}}


class TestTheBasisOfOneSolve:
    @pytest.mark.parametrize(
        ('solver', 'change', 'options', 'read'),
        [
            *(pytest.param(s, INTEGRAL, None, 'variable_basis', id=f'mixed-integer-{s}') for s in NO_CROSSOVER),
            *(
                pytest.param(s, {}, NO_CROSSOVER[s], 'variable_basis', id=f'interior-point-without-crossover-{s}')
                for s in NO_CROSSOVER
            ),
            pytest.param('gurobi', DISC, None, 'constraint_basis', id='a-quadratic-constraint-gurobi'),
        ],
    )
    def test_a_solve_that_ended_on_no_basis_says_why(self, solver: str, change, options, read: str) -> None:
        if not SOLVERS[solver].is_available():
            pytest.skip(f'{solver} is not installed here')
        with (
            sps.solve({**VERTEX.spec, **change}, {}, solver, solver_options=options, outputs=BASIS_ONLY) as answer,
            pytest.raises(SpecsolveError, match=NO_BASIS[:40]),
        ):
            getattr(answer, read)('x' if read == 'variable_basis' else 'cap')

    @pytest.mark.parametrize('side', ['columns', 'rows'])
    def test_a_basis_that_does_not_span_the_model_is_refused(self, monkeypatch: pytest.MonkeyPatch, side: str) -> None:
        """A basis is positional, as a primal is, so one a member reads short is a different model's."""

        class Crooked(Highs):
            def _basis(self):
                columns, rows = super()._basis()
                return (columns[:-1], rows) if side == 'columns' else (columns, rows[:-1])

        monkeypatch.setitem(SOLVERS, 'highs', Crooked)
        which = {'columns': 'column basis values for a model with 5', 'rows': 'row basis values for a model with 4'}
        with pytest.raises(SpecsolveError, match=which[side]):
            sps.solve(*VERTEX.inputs, outputs=BASIS_ONLY)

    def test_a_sweep_of_slices_that_ended_on_no_basis_says_why(self) -> None:
        sweep = sps.solve_over(
            DISPATCH_SPEC,
            scenario_sources(),
            sps.EachLabel('scenario'),
            solver_options=NO_CROSSOVER['highs'],
            outputs=BASIS_ONLY,
        )
        with pytest.raises(SpecsolveError, match=NO_BASIS[:40]):
            sweep.variable_basis('p')


# --- outputs ---


class TestTheRequest:
    @pytest.mark.parametrize(
        'verb',
        [
            pytest.param(lambda outputs: sps.solve(*DISPATCH.inputs, outputs=outputs), id='solve'),
            pytest.param(lambda outputs: sps.build(*DISPATCH.inputs).solve(outputs=outputs), id='model-solve'),
            pytest.param(
                lambda outputs: sps.solve_over(DISPATCH_SPEC, scenario_sources(), OUTPUTS_SCENARIO, outputs=outputs),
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
        self, monkeypatch, verb, outputs, refusal: str
    ) -> None:
        """A typo costs nothing: the refusal comes before the first model, not after the solve."""
        assert {carried.output for carried in OUTPUT_KINDS.values()} == set(OUTPUTS), (
            'an output that carries no kind would be asked for and hold nothing'
        )

        def built(*args: object, **kwargs: object) -> None:
            raise AssertionError('a model was built for a request that names no output')

        monkeypatch.setattr('specsolve._api.build', built)
        monkeypatch.setattr('specsolve._sweep.solve_over.build', built)
        with pytest.raises(sps.errors.SpecsolveError, match=refusal):
            verb(outputs)


def _clear_of_ties() -> dict[str, object]:
    """``scenario_sources`` with every load half a unit higher, so no scenario has two bases to end on.

    As it stands ``mid`` opens on a load of exactly wind's capacity: one point with two bases, and a serial sweep,
    which carries on from the slice before, ends on the other one, its reduced costs and basis then differing.
    """
    sources = scenario_sources()
    return sources | {'load': sources['load'].with_columns(pl.col('value') + 0.5)}


@pytest.fixture(scope='module')
def alone() -> dict[str, Result]:
    """Each scenario built and solved by itself, so nothing reaches it from another slice."""
    return {
        key: sps.build_slice(DISPATCH_SPEC, _clear_of_ties(), OUTPUTS_SCENARIO, key).solve(outputs=EVERY)
        for key in ('low', 'mid', 'high')
    }


class TestEveryShapeAnAnswerTakes:
    @pytest.mark.parametrize('kind', KINDS)
    @pytest.mark.parametrize('swept', sweep_shapes())
    def test_a_sweep_reads_each_slice_as_that_slice_solved_alone(
        self, swept, kind: str, alone: dict[str, Result], tmp_path: Path
    ) -> None:
        """Every output of every slice, whichever way the sweep ran and wherever its answer is read or scanned from."""
        sweep = swept(tmp_path, DISPATCH_SPEC, _clear_of_ties(), OUTPUTS_SCENARIO, outputs=EVERY)
        read = getattr(sweep, kind)(ENTRY[kind])
        slices = read.partition_by('scenario', as_dict=True, include_key=False)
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
        keys = sorted(set(read.columns) - {'value'})
        assert sweep.scan(ENTRY[kind], kind=kind).collect().sort(keys).equals(read.sort(keys)), (
            f'a scan of the {kind} collects to what the reader reads'
        )

    @pytest.mark.parametrize('kind', KINDS)
    @pytest.mark.parametrize(
        'opened', [pytest.param(sps.read_archive, id='read'), pytest.param(sps.scan_archive, id='scanned')]
    )
    def test_an_archive_holds_each_output_as_the_solve_read_it(self, opened, kind: str, tmp_path: Path) -> None:
        """The reader and the bridges both read an output back as the live solve read it."""
        with sps.solve(*DISPATCH.inputs, outputs=EVERY, archive=tmp_path / 'run') as answer:
            live = getattr(answer, kind)(ENTRY[kind])
        archived = opened(tmp_path / 'run')
        assert getattr(archived, kind)(ENTRY[kind]).equals(live), (
            f'the {kind} table read off the archive is the live one'
        )
        pytest.importorskip('pandas', reason='specsolve does not install pandas, and the floors environment has none')
        assert archived.to_pandas(ENTRY[kind], kind=kind)['value'].tolist() == live['value'].to_list(), (
            'the bridges read an output through the same reader'
        )

    @pytest.mark.parametrize('answered', [*OUTPUTS_RESULTS, *OUTPUTS_SWEEPS])
    @pytest.mark.parametrize('kind', KINDS)
    @pytest.mark.parametrize(
        'read',
        [
            pytest.param(lambda answer, kind: getattr(answer, kind)(ENTRY[kind]), id='reader'),
            pytest.param(lambda answer, kind: answer.to_pandas(ENTRY[kind], kind=kind), id='to-pandas'),
            pytest.param(lambda answer, kind: answer.to_dataset(kind=kind), id='to-dataset'),
        ],
    )
    def test_an_output_not_asked_for_is_neither_written_nor_read(
        self, answered, kind: str, read, tmp_path: Path
    ) -> None:
        """The default answer stays the size it was asked to be, and every way to read the rest names its output."""
        answer = answered(NO_OUTPUTS, tmp_path)
        assert not list(tmp_path.rglob(kind)), f'no {kind} directory anywhere an answer was written'
        asked = re.escape(f"Solve again with outputs={{'{OUTPUT_KINDS[kind].output}'}}")
        with pytest.raises(sps.errors.SpecsolveError, match=asked):
            read(answer, kind)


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
        assert sps.read_archive(out).activity('balance')['value'].to_list() == pytest.approx(
            DISPATCH.sources['load']['value'].to_list()
        ), 'the outputs this package knows still read back'

    def test_an_archive_resumes_only_with_the_outputs_it_was_solved_with(self, tmp_path: Path) -> None:
        """A slice on disk carries what it was solved with, so a resume asking for other outputs would mix two answers."""
        at = tmp_path / 'run'
        first = sps.solve_over(DISPATCH_SPEC, scenario_sources(), OUTPUTS_SCENARIO, archive=at, outputs=ACTIVITY)
        again = sps.solve_over(DISPATCH_SPEC, scenario_sources(), OUTPUTS_SCENARIO, archive=at, outputs=ACTIVITY)
        assert again.activity('balance').equals(first.activity('balance'))
        with pytest.raises(
            sps.errors.SpecsolveError, match=r"outputs=\['activity'\], and this run asks for outputs=\[\]"
        ):
            sps.solve_over(DISPATCH_SPEC, scenario_sources(), OUTPUTS_SCENARIO, archive=at)

    def test_a_window_sweep_stitches_the_activity_as_it_stitches_the_duals(self, tmp_path: Path) -> None:
        """A snapshot carries the activity of the window whose horizon holds it; ``per_window`` reads every window."""
        sweep = sps.solve_over(
            WINDOW,
            span_sources(12),
            replace(WINDOW_AXIS, carry={'soc_initial': 'soc'}),
            outputs=ACTIVITY,
            archive=tmp_path / 'run',
        )
        stitched = sweep.activity('balance').sort('snapshot')
        assert stitched['value'].to_list() == pytest.approx(span_sources(12)['load']['value'].to_list()), (
            'an equality balance, so each snapshot carries its own load'
        )
        archive = sps.read_archive(tmp_path / 'run')
        assert isinstance(archive, sps.types.Sweep)
        assert archive.activity('balance').sort('snapshot').equals(stitched)
        assert archive.activity('balance', per_window=True).equals(sweep.activity('balance', per_window=True))


# --- warehouse ---


class TestTheTypesEveryReaderAgreesOn:
    def test_an_unsigned_integer_int64_cannot_hold_is_archived_as_it_arrived(self) -> None:
        table = _with_run(pl.LazyFrame({'id': pl.Series([2**64 - 1], dtype=pl.UInt64)}), 'run').collect()
        assert table['id'].to_list() == [2**64 - 1], (
            'a UInt64 past Int64 keeps its value rather than failing the archive'
        )
