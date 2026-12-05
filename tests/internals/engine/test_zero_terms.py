"""A term whose coefficient is exactly zero is left out before it is placed on its row, and the model is the one it was.

The objective, and a constraint whose every row holds a variable added as it
stands, drop their exact zeros before assembly would prune them. Each case here
writes the model both ways, with the shortcut and with it switched off, and
holds the two to the same LP file or the same refusal: a zero term left out
early can cost a row its only term, or hide a coefficient that zero times an
infinity or a missing divisor makes undefined.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import polars as pl
import pytest

import specsolve as sps
from specsolve._engine import assembly
from specsolve._names import COEFF
from specsolve.errors import DataError
from tests.conftest import nothing_by_position

if TYPE_CHECKING:
    from pathlib import Path

SPEC = {
    'dimensions': {'i': {'dtype': 'int', 'ordered': True}},
    'parameters': {
        'a': {'dims': ['i']},
        'z': {'dims': ['i']},
        'za': {'dims': ['i'], 'missing': 'absent'},
        'd': {'dims': ['i']},
        'big': {'dims': ['i']},
    },
    'variables': {
        'x': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 10}},
        'v': {'dims': ['i'], 'bounds': {'lower': 0, 'upper': 10}},
        'w': {'dims': ['i'], 'where': 'a > 0', 'missing': 0, 'bounds': {'lower': 0, 'upper': 10}},
    },
    'expressions': {
        'av': {'dims': ['i'], 'expression': 'a * v'},
        'k': {'dims': ['i'], 'cases': {'positive': {'when': 'a > 0', 'expression': 'v'}}, 'otherwise': '(v / d) * z'},
    },
    'objective': {'sense': 'minimize', 'expression': 'sum(x) + sum(v)'},
}

SOURCES = {
    'i': [0, 1, 2],
    'a': pl.DataFrame({'i': [0, 1, 2], 'value': [1.0, 0.0, 2.0]}),
    'z': pl.DataFrame({'i': [0, 1, 2], 'value': [0.0, 0.0, 0.0]}),
    'za': pl.DataFrame({'i': [0, 1], 'value': [0.0, 0.0]}),
    'd': pl.DataFrame({'i': [0, 1, 2], 'value': [1.0, 0.0, 1.0]}),
    'big': pl.DataFrame({'i': [0, 1, 2], 'value': [1.0, math.inf, 1.0]}),
}


def _outcome(spec: dict, path: Path) -> str:
    """The written model, or the refusal in full."""
    try:
        sps.write(spec, SOURCES, path)
    except DataError as error:
        return f'{type(error).__name__}: {error}'
    return path.read_text()


def _row(expression: str) -> dict:
    return {'row': {'dims': ['i'], 'expression': expression}}


class TestTheModelIsTheOneItWas:
    @pytest.mark.parametrize(
        ('constraints', 'objective'),
        [
            pytest.param(_row('x >= a * v'), None, id='a-row-held-by-its-own-variable'),
            pytest.param(_row('x >= z * v'), None, id='a-factor-zero-at-every-row'),
            pytest.param(_row('x >= za * v'), None, id='a-factor-zero-at-every-row-it-has-keeps-its-presence'),
            pytest.param(_row('a * v >= 1'), None, id='a-row-of-only-zeros-with-no-variable-of-its-own'),
            pytest.param(_row('w + a * v >= 1'), None, id='a-variable-that-reads-zero-where-it-is-absent'),
            pytest.param(
                {'held': _row('x >= av')['row'], 'unheld': _row('av >= 1')['row']},
                None,
                id='a-named-product-the-row-it-holds-built-first',
            ),
            pytest.param(_row('x >= 1'), 'sum(x * x * z) + sum(v * a)', id='an-objective'),
            pytest.param(_row('x >= (v * a) / d'), None, id='zero-over-a-zero-divisor'),
            pytest.param(_row('x >= (v / d) * a'), None, id='an-infinite-coefficient-times-zero'),
            pytest.param(_row('x >= (v * big) * a'), None, id='an-infinite-factor-then-zero'),
            pytest.param(_row('x >= (v * a) * big'), None, id='zero-then-an-infinite-factor'),
            pytest.param(_row('x >= 1'), 'sum(v * a * big)', id='an-infinite-objective-coefficient-times-zero'),
            pytest.param(_row('x >= k * a'), None, id='a-region-zero-times-an-infinity-then-zero'),
        ],
    )
    def test_a_zero_term_left_out_builds_the_model_it_was(
        self, monkeypatch, tmp_path: Path, constraints: dict, objective: str | None
    ) -> None:
        spec = {**SPEC, 'constraints': constraints}
        if objective is not None:
            spec['objective'] = {'sense': 'minimize', 'expression': objective}
        left_out = _outcome(spec, tmp_path / 'left_out.lp')
        monkeypatch.setattr(assembly, '_without_zeros', lambda terms: terms)
        kept = _outcome(spec, tmp_path / 'kept.lp')
        assert left_out == kept, 'leaving the zero terms out changed what the build does'


class TestWhatLeavesAndWhatStays:
    @pytest.mark.parametrize(
        ('expression', 'terms'),
        [
            pytest.param('x >= a * v', 5, id='held-by-x-the-zero-at-1-left-out'),
            pytest.param('x >= z * v', 3, id='held-by-x-a-zero-factor-stacks-nothing'),
            pytest.param('a * v >= 1', 3, id='not-held-the-zero-stacked-for-its-row'),
        ],
    )
    def test_a_row_held_by_its_own_variable_stacks_no_zero(self, monkeypatch, expression: str, terms: int) -> None:
        """The matrix share stacks the terms a row is joined onto; a zero left out is one fewer."""
        nothing_by_position(monkeypatch.setattr)
        stacked = []
        share = assembly.Assembly._matrix_share

        def spied(self, share_stack, name, *expressions, **order):
            stacked.append(share_stack.height)
            return share(self, share_stack, name, *expressions, **order)

        monkeypatch.setattr(assembly.Assembly, '_matrix_share', spied)
        sps.build({**SPEC, 'constraints': _row(expression)}, SOURCES).close()
        assert stacked == [terms], f'{expression} stacked {stacked} terms, not {terms}'

    def test_only_an_exact_zero_leaves_a_term(self) -> None:
        """A null and a NaN are coefficients the refusals read, so they stay; no spec here reaches a null, so this asks the filter."""
        terms = pl.LazyFrame({COEFF: [0.0, None, math.nan, 2.0, -0.0]})
        kept = assembly._without_zeros(terms).collect()[COEFF].to_list()
        assert kept[0] is None, 'a null stays for the refusal of a divisor with no value'
        assert math.isnan(kept[1]), 'a NaN stays for the refusal of a coefficient that is not finite'
        assert kept[2:] == [2.0], 'every zero leaves, a negative zero too'
