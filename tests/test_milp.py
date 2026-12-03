"""A unit-commitment MILP through both lanes, and the integrality a sink is handed for it.

The bounds of an integer variable are in ``frozen/milp.yaml``.
"""

from __future__ import annotations

from typing import get_args

import numpy as np
import polars as pl
import pytest
from mathspec import program

from specsolve._sinks.highs import Highs
from tests.differential import differential
from tests.models import COMMITMENT_YAML


@pytest.fixture
def commitment_run(commitment_inputs):
    """The commitment model solved through both lanes, engine still open."""
    data = commitment_inputs
    with differential(COMMITMENT_YAML, data) as run:
        yield run


class TestAUnitCommitmentOnBothLanes:
    def test_commitment_milp_agrees_and_stays_integral(self, commitment_inputs):
        """Both lanes agree, the binaries are integral, and the LP file says so."""
        data = commitment_inputs

        with differential(COMMITMENT_YAML, data, lp=True) as run:
            assert float(run.model.solution['u'].sum()) < run.model.solution['u'].size, (
                'u is not all-1 at the optimum, so commitment actually binds'
            )

            u = run.result.to_pandas('u')['value'].to_numpy()
            assert np.allclose(u, np.round(u), atol=1e-6), 'a binary variable takes an integral value'
            assert set(np.round(u)) <= {0.0, 1.0}, 'and that value is 0 or 1'

            assert 'binary' in run.lp.read_text(), 'the LP file carries integrality, not just bounds'

    def test_the_highs_solver_takes_integrality_over_the_whole_column_index(self, commitment_run):
        """Integrality is applied by column index, so a short, shifted or reordered vector moves the objective."""
        tables = commitment_run.relational._built.tables
        with Highs(tables, None) as sink:
            loaded = sink.run(tables)
        assert loaded.status.is_ok
        assert loaded.objective == pytest.approx(commitment_run.oracle, rel=1e-9)

        held = commitment_run.relational._built.variables['u']
        u = held.share(loaded.primal).to_numpy()
        assert set(np.round(u)) <= {0.0, 1.0}, 'integrality landed on the wrong columns'

    def test_highs_numbers_a_continuous_column_zero_and_an_integer_one(self):
        """The boolean integrality vector widens to HiGHS's variable types only while these two members keep 0 and 1."""
        highspy = pytest.importorskip('highspy')
        assert int(highspy.HighsVarType.kContinuous) == 0, 'a continuous column is what a False widens to'
        assert int(highspy.HighsVarType.kInteger) == 1, 'an integer column is what a True widens to'

    def test_cols_vtype_is_an_enum_over_every_declared_domain(self, commitment_run):
        """``cols.vtype`` is an Enum over ``program.VariableDomain``, so a fourth domain fails at the build."""
        vtype = commitment_run.relational._built.tables.cols.schema['vtype']
        held = set(commitment_run.relational._built.tables.cols['vtype'].unique().to_list())

        assert isinstance(vtype, pl.Enum), f'vtype is {vtype}, so it stores a word per column'
        assert set(vtype.categories.to_list()) == set(get_args(program.VariableDomain))
        assert held == {'continuous', 'binary'}, 'this model declares both, so both must survive the stack'
