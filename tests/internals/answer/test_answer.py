"""The answer, from the inside, a topic to a class: these tests patch a function or read a private name."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
import pytest

import specsolve as sps
from specsolve._answer import ENTRIES, NO_BASIS, OUTPUT_KINDS, OUTPUTS
from specsolve._archive_layout import _writer_for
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
    scenario_sources,
)

if TYPE_CHECKING:
    from pathlib import Path

    from specsolve.types import Output, Result


# --- basis ---

INTEGER = {
    **VERTEX.spec,
    'variables': {
        **VERTEX.spec['variables'],
        'u': {'dims': [], 'bounds': {'lower': 0, 'upper': 2}, 'domain': 'integer'},
    },
}

#: Each sink's own way to an LP answer that is not a vertex. HiGHS's presolve
#: solves this model outright and then reports its status as unknown.
NO_CROSSOVER = {
    'highs': {'solver': 'ipm', 'run_crossover': 'off', 'presolve': 'off'},
    'gurobi': {'Method': 2, 'Crossover': 0},
    'xpress': {'lpflags': 4, 'crossover': 0},
}


class TestTheBasisOfOneSolve:
    @pytest.mark.parametrize(
        ('spec', 'how'),
        [
            pytest.param(INTEGER, None, id='mixed-integer'),
            pytest.param(VERTEX.spec, 'no-crossover', id='interior-point-without-crossover'),
        ],
    )
    def test_a_solve_that_ended_on_no_basis_says_why(self, solver_name: str, spec: dict, how: str | None) -> None:
        options = NO_CROSSOVER[solver_name] if how else None
        with (
            sps.solve(spec, {}, solver_name=solver_name, solver_options=options, outputs=BASIS_ONLY) as answer,
            pytest.raises(SpecsolveError, match=NO_BASIS[:40]),
        ):
            answer.variable_basis('x')

    def test_a_model_with_a_quadratic_constraint_ends_on_no_basis(self) -> None:
        """Gurobi solves one by barrier, which has no crossover to a vertex for it to take."""
        pytest.importorskip('gurobipy')
        spec = {
            **VERTEX.spec,
            'constraints': {**VERTEX.spec['constraints'], 'disc': {'dims': [], 'expression': 'x*x + y*y <= 9'}},
        }
        with (
            sps.solve(spec, {}, solver_name='gurobi', outputs=BASIS_ONLY) as answer,
            pytest.raises(SpecsolveError, match=NO_BASIS[:40]),
        ):
            answer.constraint_basis('cap')

    @pytest.mark.parametrize('side', ['columns', 'rows'])
    def test_a_basis_that_does_not_span_the_model_is_refused(self, monkeypatch: pytest.MonkeyPatch, side: str) -> None:
        """A basis is positional, as a primal is, so one a member reads short is a different model's."""
        from specsolve._sinks import SOLVERS
        from specsolve._sinks.highs import Highs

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


class TestTheBasisOfASweep:
    def test_a_sweep_of_slices_that_ended_on_no_basis_says_why(self, tmp_path: Path) -> None:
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

EVERY: frozenset[Output] = frozenset(OUTPUTS)

#: An entry of the dispatch model for each kind of table an output carries: its one constraint, or its one variable.
ENTRY = {kind: 'balance' if ENTRIES[kind] == 'constraint' else 'p' for kind in OUTPUT_KINDS}
OUTPUT_KIND_PARAMS = [pytest.param(kind, id=kind.replace('_', '-')) for kind in OUTPUT_KINDS]


class TestTheRequest:
    def test_every_output_carries_a_kind_and_every_kind_has_its_output(self) -> None:
        assert {carried.output for carried in OUTPUT_KINDS.values()} == set(OUTPUTS), (
            'an output that carries no kind would be asked for and hold nothing'
        )
        assert ('primal', 'dual', 'expression', *OUTPUT_KINDS) == tuple(ENTRIES), (
            'every kind but the three every solve answers with is carried by an output'
        )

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
                lambda: sps.solve_over(DISPATCH_SPEC, scenario_sources(), OUTPUTS_SCENARIO, outputs={'activty'}),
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
        key: sps.build_slice(DISPATCH_SPEC, _clear_of_ties(), OUTPUTS_SCENARIO, key).solve(outputs=EVERY)
        for key in ('low', 'mid', 'high')
    }


class TestEveryShapeAnAnswerTakes:
    @pytest.mark.parametrize('kind', OUTPUT_KIND_PARAMS)
    @pytest.mark.parametrize('swept', sweep_shapes())
    def test_a_sweep_reads_each_slice_as_that_slice_solved_alone(
        self, swept, kind: str, alone: dict[str, Result], tmp_path: Path
    ) -> None:
        """Every output of every slice, whichever way the sweep ran and wherever its answer is read from."""
        sweep = swept(tmp_path, DISPATCH_SPEC, _clear_of_ties(), OUTPUTS_SCENARIO, outputs=EVERY)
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

    @pytest.mark.parametrize('answered', [*OUTPUTS_RESULTS, *OUTPUTS_SWEEPS])
    @pytest.mark.parametrize('kind', OUTPUT_KIND_PARAMS)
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
        answer = answered(NO_OUTPUTS, tmp_path)
        asked = re.escape(f"Solve again with outputs={{'{OUTPUT_KINDS[kind].output}'}}")
        with pytest.raises(sps.errors.SpecsolveError, match=asked):
            read(answer, kind)


# --- warehouse ---


class TestTheTypesEveryReaderAgreesOn:
    def test_an_unsigned_integer_int64_cannot_hold_is_archived_as_it_arrived(self, tmp_path: Path) -> None:
        _writer_for('run')(pl.LazyFrame({'id': pl.Series([2**64 - 1], dtype=pl.UInt64)}), tmp_path / 'id.parquet')
        table = pl.read_parquet(tmp_path / 'id.parquet')
        assert table['id'].to_list() == [2**64 - 1], (
            'a UInt64 past Int64 keeps its value rather than failing the archive'
        )
