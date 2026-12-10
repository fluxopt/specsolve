"""Whether a sink takes a model is asked of the model that was built, not of the file, and needs no installed solver.

What a solve on HiGHS says of a set is in ``frozen/sink_refusal.yaml``.
"""

from __future__ import annotations

import re

import polars as pl
import pytest

import specsolve as sps
from specsolve._sinks import SOLVERS, WRITERS
from specsolve.errors import SpecsolveError
from tests.models import (
    SINK_REFUSAL_INTEGRAL,
    SINK_REFUSAL_PLAIN,
    SINK_REFUSAL_SOURCES,
    SINK_REFUSAL_WITH_A_SET,
    sink_refusal_of,
)

#: The same model at degree 2, in each of the two positions the language takes it.
WITH_A_QUADRATIC_OBJECTIVE = SINK_REFUSAL_PLAIN | {
    'objective': {'sense': 'minimize', 'expression': 'sum(p * p, over=g)'}
}
WITH_A_QUADRATIC_ROW = SINK_REFUSAL_PLAIN | {
    'constraints': {**SINK_REFUSAL_PLAIN['constraints'], 'ball': {'dims': ['g'], 'expression': 'p * p <= 9'}}
}


def _refusing(spec, sources=SINK_REFUSAL_SOURCES) -> set[str]:
    """Every shipped sink that would turn the built model away."""
    return {name for name in (*SOLVERS, *WRITERS) if sink_refusal_of(spec, name, sources) is not None}


class TestWhatASinkIsAskedOf:
    """The model that was built, not the file."""

    def test_a_plain_lp_is_taken_by_every_sink(self):
        assert _refusing(SINK_REFUSAL_PLAIN) == set(), 'a model inside the common subset is turned away nowhere'

    def test_which_shipped_sinks_refuse_what_the_language_can_say(self):
        """Which shipped sink refuses a set or degree 2, named individually."""
        assert _refusing(SINK_REFUSAL_WITH_A_SET) == {'highs'}, (
            'the one shipped sink with no SOS concept, and nothing rewrites for it'
        )
        assert _refusing(WITH_A_QUADRATIC_OBJECTIVE) == {'xpress', '.mps'}, (
            'the two with no path for a Hessian: xpress ships one and this package hands it none, '
            'and MPS spells it in a section this writer does not write'
        )
        assert _refusing(WITH_A_QUADRATIC_ROW) == {'highs', 'xpress', '.mps'}, (
            'and a quadratic row, which HiGHS has no method for at all'
        )

    @pytest.mark.parametrize(
        ('spec', 'sources'),
        [
            pytest.param(
                SINK_REFUSAL_INTEGRAL
                | {
                    'objective': {
                        'sense': 'minimize',
                        'expression': 'sum(p * cost, over=g) + sum(p * p * cost, over=g)',
                    }
                },
                SINK_REFUSAL_SOURCES | {'cost': pl.DataFrame({'g': ['a', 'b'], 'value': [0.0, 0.0]})},
                id='a-square-the-data-prices-at-zero-beside-integrality',
            ),
            pytest.param(
                SINK_REFUSAL_PLAIN
                | {
                    'constraints': {
                        **SINK_REFUSAL_PLAIN['constraints'],
                        'ball': {'dims': ['g'], 'expression': 'p * p * cost <= 9'},
                    }
                },
                SINK_REFUSAL_SOURCES | {'cost': pl.DataFrame({'g': ['a', 'b'], 'value': [0.0, 0.0]})},
                id='a-quadratic-row-whose-squares-are-all-zero',
            ),
            pytest.param(
                SINK_REFUSAL_INTEGRAL
                | {
                    'variables': {
                        'p': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 10}},
                        'n': {'dims': ['g'], 'domain': 'integer', 'where': 'cost > 100', 'bounds': {'lower': 0}},
                    },
                    'objective': {'sense': 'minimize', 'expression': 'sum(p * cost, over=g) + sum(p * p, over=g)'},
                },
                SINK_REFUSAL_SOURCES,
                id='an-integer-variable-no-column-is-built-for-beside-a-square',
            ),
            pytest.param(
                SINK_REFUSAL_PLAIN
                | {
                    'variables': {
                        **SINK_REFUSAL_PLAIN['variables'],
                        's': {'dims': ['g'], 'where': 'cost > 100', 'bounds': {'lower': 0, 'upper': 1}},
                    },
                    'sos': {'pick': {'variable': 's', 'along': 'g', 'type': 1}},
                },
                SINK_REFUSAL_SOURCES,
                id='a-set-on-a-variable-no-column-is-built-for',
            ),
        ],
    )
    def test_what_the_file_declares_and_the_data_never_builds_asks_highs_for_nothing(self, spec, sources):
        """Each case declares a construct HiGHS refuses over data that builds none of it, and HiGHS solves the LP."""
        assert sink_refusal_of(spec, 'highs', sources) is None, 'the built model asks for nothing highs lacks'
        with sps.solve(spec, dict(sources)) as result:
            assert result.is_ok

    @pytest.mark.parametrize(
        ('spec', 'sink', 'verb'),
        [
            pytest.param(
                SINK_REFUSAL_WITH_A_SET, 'highs', lambda model, tmp: model.solve(solver_name='highs'), id='solve'
            ),
            pytest.param(WITH_A_QUADRATIC_ROW, '.mps', lambda model, tmp: model.write(tmp / 'm.mps'), id='write'),
        ],
    )
    def test_check_refuses_exactly_what_the_verb_refuses(self, spec, sink, verb, tmp_path):
        """One path, one message: a CI job that checks instead of solving learns the same thing."""
        with sps.build(spec, dict(SINK_REFUSAL_SOURCES)) as model:
            with pytest.raises(SpecsolveError) as checked:
                model.check_sink(sink)
            with pytest.raises(SpecsolveError) as acted:
                verb(model, tmp_path)
        assert str(checked.value) == str(acted.value)


class TestHowARefusalNamesTheSinks:
    def test_an_unknown_sink_names_the_ones_there_are(self):
        with (
            sps.build(SINK_REFUSAL_PLAIN, dict(SINK_REFUSAL_SOURCES)) as model,
            pytest.raises(SpecsolveError, match='unknown sink') as refused,
        ):
            model.check_sink('cplex')
        assert re.search(r'\.lp, \.mps, gurobi, highs, xpress', str(refused.value)), (
            'the refusal lists every sink there is, so a reader picks one instead of guessing'
        )
