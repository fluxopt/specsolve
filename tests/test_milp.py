"""vtype: a unit-commitment MILP through both backends.

Binary commitment variables u with p <= p_max * u and a fixed commitment
cost. Verifies the relational backend's vtype path end to end: cols vtype
column, HiGHS changeColsIntegrality in the `highs` solver, and the LP binary
section. Then the bounds of an integer variable, read as the whole numbers
they admit.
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
        """Every column's variable type crosses, in index order, in the one load.

        Integrality is applied by column index, so a vector that is short, shifted
        or in another order reassigns which variables are integral and the
        objective moves. A binary model is the sharp case.
        """
        tables = commitment_run.relational._built.tables
        with Highs(tables, None) as sink:
            loaded = sink.run(tables)
        assert loaded.status.is_ok
        assert loaded.objective == pytest.approx(commitment_run.oracle, rel=1e-9)

        held = commitment_run.relational._built.variables['u']
        u = held.share(loaded.primal).to_numpy()
        assert set(np.round(u)) <= {0.0, 1.0}, 'integrality landed on the wrong columns'

    def test_highs_numbers_a_continuous_column_zero_and_an_integer_one(self):
        """The two numbers the sink tables' boolean integrality vector *is*.

        ``_built`` widens ``cols.integral`` — one boolean per column — straight to
        the ``int32`` vector HiGHS reads as variable types, which is only the same
        vector while these two enum members keep these two values. A HiGHS release
        that renumbers them would silently declare every continuous column
        something else, so it fails here instead.
        """
        highspy = pytest.importorskip('highspy')
        assert int(highspy.HighsVarType.kContinuous) == 0, 'a continuous column is what a False widens to'
        assert int(highspy.HighsVarType.kInteger) == 1, 'an integer column is what a True widens to'

    def test_cols_vtype_is_an_enum_over_every_declared_domain(self, commitment_run):
        """``cols.vtype`` is an Enum, and its members are ``program.VariableDomain``.

        An Enum refuses a value outside it, so a fourth domain added to the program
        and not reaching the column fails where the column is built.
        """
        vtype = commitment_run.relational._built.tables.cols.schema['vtype']
        held = set(commitment_run.relational._built.tables.cols['vtype'].unique().to_list())

        assert isinstance(vtype, pl.Enum), f'vtype is {vtype}, so it stores a word per column'
        assert set(vtype.categories.to_list()) == set(get_args(program.VariableDomain))
        assert held == {'continuous', 'binary'}, 'this model declares both, so both must survive the stack'


def _one_integer(lower: float, upper: float, sense: str) -> dict:
    return {
        'dimensions': {'g': {'dtype': 'str'}},
        'parameters': {'lo': {'dims': []}, 'hi': {'dims': []}},
        'variables': {'v': {'dims': ['g'], 'bounds': {'lower': 'lo', 'upper': 'hi'}, 'domain': 'integer'}},
        'constraints': {'c': {'dims': ['g'], 'expression': 'v <= 1.5'}},
        'objective': {'sense': sense, 'expression': 'sum(v)'},
    }, {'g': ['g3'], 'lo': lower, 'hi': upper}


class TestIntegerBounds:
    """An integer variable's bounds are read as the whole numbers they admit, on both lanes and in the LP file."""

    @pytest.mark.parametrize(
        ('lower', 'upper', 'sense', 'expected'),
        [
            pytest.param(-0.5, 10.0, 'minimize', 0.0, id='a fractional lower bound rounds up'),
            pytest.param(-10.0, 0.5, 'maximize', 0.0, id='a fractional upper bound rounds down'),
            pytest.param(1.0000000001, 10.0, 'minimize', 1.0, id='a lower bound a hair above a whole number keeps it'),
        ],
    )
    def test_an_integer_variable_reads_its_bounds_as_whole_numbers(
        self, lower: float, upper: float, sense: str, expected: float
    ) -> None:
        """HiGHS answered a lower bound of -0.5 as optimal with no feasible values, and the linopy lane as -0.5 (#2048)."""
        spec, sources = _one_integer(lower, upper, sense)
        with differential(spec, sources, lp=True) as run:
            assert run.oracle == pytest.approx(expected), f'v is the whole number nearest its bound, {expected}'
