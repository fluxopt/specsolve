"""Basis status: where each column and row sat when the solve ended, in one vocabulary on every sink.

The oracle is ``VERTEX``, an LP whose vertex is worked out by hand so that every status but ``superbasic`` appears.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

import specsolve as sps
from tests.models import BASIS_ONLY, VERTEX

if TYPE_CHECKING:
    from pathlib import Path


#: ``x = 2.5`` and ``y = 1.5`` sit where ``cap`` and ``floor`` cross, ``w = 2``
#: is what ``fixed`` leaves it, ``u`` is pushed onto its cap, and ``z`` cannot
#: move.
BY_HAND_COLUMNS = {'x': 'basic', 'y': 'basic', 'z': 'fixed', 'w': 'basic', 'u': 'at_upper'}
BY_HAND_ROWS = {'cap': 'at_upper', 'floor': 'at_lower', 'fixed': 'fixed', 'loose': 'basic'}


class TestTheBasisOfOneSolve:
    def test_every_sink_reads_the_same_basis_in_the_same_words(self, solver_name: str) -> None:
        with sps.solve(*VERTEX.inputs, solver_name=solver_name, outputs=BASIS_ONLY) as answer:
            columns = {name: answer.variable_basis(name)['value'].item() for name in BY_HAND_COLUMNS}
            rows = {name: answer.constraint_basis(name)['value'].item() for name in BY_HAND_ROWS}
        assert columns == BY_HAND_COLUMNS, 'the columns of the vertex worked out by hand'
        assert rows == BY_HAND_ROWS, 'a binding row reads the side its right-hand side bounds, a loose one basic'

    def test_a_basis_reads_back_as_an_enum_of_the_five_statuses(self) -> None:
        with sps.solve(*VERTEX.inputs, outputs=BASIS_ONLY) as answer:
            dtype = answer.variable_basis('x')['value'].dtype
        assert dtype == pl.Enum(['basic', 'at_lower', 'at_upper', 'fixed', 'superbasic']), 'the five words, in order'

    def test_a_constraint_named_as_a_variable_keeps_its_own_basis(self, tmp_path: Path) -> None:
        """A constraint may share a variable's name, so the two halves of a basis lie in directories of their own."""
        constraints = {('x' if name == 'loose' else name): row for name, row in VERTEX.spec['constraints'].items()}
        spec = {**VERTEX.spec, 'constraints': constraints}
        sps.solve(spec, {}, outputs=BASIS_ONLY, archive=tmp_path / 'case')
        loaded = sps.scan_archive(tmp_path / 'case')
        archived = sps.read_archive(tmp_path / 'case')
        assert isinstance(archived, sps.types.Result)
        catalog = pl.read_parquet(tmp_path / 'case' / 'catalog.parquet').filter(pl.col('name') == 'x')

        for answer in (loaded, archived):
            assert answer.variable_basis('x')['value'].item() == 'basic', 'the variable x is inside its bounds'
            assert answer.constraint_basis('x')['value'].item() == 'basic', 'the constraint x is not binding'
        assert {'answer/variable_basis/x.parquet', 'answer/constraint_basis/x.parquet'} <= set(catalog['path']), (
            'the catalog names each half of the basis at its own path'
        )
