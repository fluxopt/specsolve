"""The certificate an infeasible solve leaves, and the one convention the sinks sign it with."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

import specsolve as sps
from specsolve._sinks import SOLVERS
from specsolve.errors import SpecsolveError
from tests.models import SHORT

if TYPE_CHECKING:
    from pathlib import Path


class TestContract:
    class TestTheCertificate:
        def test_every_sink_signs_a_row_the_same_way(self, solver_name: str) -> None:
            """A driver reads a ray without asking who solved, one weight per row by the constraint's own coordinates."""
            with sps.build(*SHORT.inputs) as model:
                answer = model.solve(solver_name=solver_name, solver_options=SHORT.options[solver_name])
            assert answer.termination_condition == 'infeasible'
            demand = answer.dual_ray('demand')
            assert demand.columns == ['snapshot', 'value'], 'a ray is tidy over the dimensions of the constraint'
            assert demand['snapshot'].to_list() == [0, 1], 'rows come back in label order'
            assert demand['value'].to_list() == pytest.approx([1.0, 0.0]), 'an unmet >= weighs positive, slack zero'
            assert answer.dual_ray('limit')['value'].to_list() == pytest.approx([-1.0, 0.0]), (
                'the <= row: opposite sign'
            )
            answer.close()

    class TestWhereThereIsNoneToRead:
        @pytest.mark.parametrize(
            ('solver', 'need', 'termination', 'names'),
            [
                pytest.param('gurobi', [3.0, 0.0], 'infeasible', 'InfUnbdInfo', id='gurobi-not-asked-for-a-ray'),
                pytest.param('xpress', [3.0, 0.0], 'infeasible', 'presolve', id='xpress-not-asked-for-a-ray'),
                pytest.param('highs', [0.5, 0.0], 'optimal', 'terminated', id='a-solve-that-found-an-answer'),
            ],
        )
        def test_a_ray_that_is_not_there_names_the_rewrite(
            self, solver: str, need: list[float], termination: str, names: str
        ) -> None:
            """Gurobi and Xpress certify only on request, and a solve with an answer says to read dual() instead."""
            if not SOLVERS[solver].is_available():
                pytest.skip(f'{solver} is not installed here')
            sources = {**SHORT.sources, 'need': pl.DataFrame({'snapshot': [0, 1], 'value': need})}
            with sps.solve(SHORT.spec, sources, solver_name=solver) as answer:
                assert answer.termination_condition == termination
                with pytest.raises(SpecsolveError, match=names):
                    answer.dual_ray('demand')

        def test_a_ray_is_named_like_every_reader_released_with_the_primals_and_never_archived(
            self, tmp_path: Path
        ) -> None:
            """An unknown name is a SpecsolveError (#2388), a closed result says so, and an archive says how to get a ray."""
            with sps.build(*SHORT.inputs) as model:
                answer = model.solve(archive=tmp_path / 'short')
            with pytest.raises(SpecsolveError):
                answer.dual_ray('nope')
            answer.close()
            with pytest.raises(SpecsolveError, match='closed'):
                answer.dual_ray('demand')
            with sps.read_archive(tmp_path / 'short') as archived:
                assert archived.termination_condition == 'infeasible'
                with pytest.raises(SpecsolveError, match='an archive holds none'):
                    archived.dual_ray('demand')
