"""The streaming subset is the language, so a construct outside it is a load error naming its context."""

from __future__ import annotations

import pytest
from mathspec import override, to_spec

import specsolve as sps
from tests.models import DISPATCH_YAML

#: ``examples/dispatch.yaml``, loaded, to vary.
DISPATCH = to_spec(DISPATCH_YAML)


class TestContract:
    class TestWhatTheLanguageAdmits:
        @pytest.mark.parametrize(
            'patch',
            [
                pytest.param({'variables': {'p': {'domain': 'binary', 'bounds': {}}}}, id='binary-variable'),
                pytest.param({'variables': {'p': {'where': 'snapshot > 2'}}}, id='where-on-a-dimension-roadmap-5b'),
                pytest.param({'objective': {'expression': 'sum(p * cost)'}}, id='affine-product'),
                pytest.param({'objective': {'expression': 'sum(p * p)'}}, id='degree-two-in-the-objective'),
                pytest.param(
                    {'constraints': {'power_balance': {'expression': 'sum(p * p, over=generator) == load'}}},
                    id='degree-two-in-a-constraint',
                ),
            ],
        )
        def test_inside_the_language(self, patch: dict) -> None:
            """Each of these compiles with no data attached, so both lanes accept it."""
            sps.check(override(DISPATCH, [patch]))

        @pytest.mark.parametrize(
            ('patch', 'says'),
            [
                pytest.param(
                    {'objective': {'expression': 'sum(cost / p)'}},
                    'divisor contains variables',
                    id='a-divisor-the-file-writes',
                ),
                pytest.param(
                    {
                        'expressions': {'price': 'dual(power_balance)'},
                        'objective': {'sense': 'minimize', 'expression': 'sum(p * cost) + sum(price)'},
                    },
                    'a dual exists only after a solve',
                    id='an-expression-the-math-reads-is-checked-where-it-is-read',
                ),
            ],
        )
        def test_outside_the_language(self, patch: dict, says: str) -> None:
            """The refusal reaches the caller through `check`, with no data attached."""
            with pytest.raises(sps.errors.LanguageError, match=says):
                sps.check(override(DISPATCH, [patch]))

        def test_an_unknown_operator_names_its_context_and_teaches_the_rewrite(self) -> None:
            """An error that pointed at another lane would tell the user to leave the language rather than restate it."""
            with pytest.raises(sps.errors.LanguageError) as refused:
                sps.check(
                    override(
                        DISPATCH,
                        [{'constraints': {'power_balance': {'expression': 'my_helper(p, over=generator) == load'}}}],
                    )
                )
            message = str(refused.value)
            for words in ('my_helper', 'power_balance', 'macro'):
                assert words in message, f'the refusal names the operator, its context and the rewrite: {message}'
            assert 'linopy' not in message.lower(), f'the refusal points at no other lane: {message}'
