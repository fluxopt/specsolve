"""The constraints and the objective build at once, and the model comes out as if they had built one after another."""

from __future__ import annotations

import time

import pytest

import specsolve as sps
from specsolve._engine import assembly
from specsolve.errors import SpecsolveError
from tests.models import TIMINGS_DATA, TIMINGS_SPEC


def _first_finishes_last(monkeypatch, fails: bool = False):
    """``balance``, the first constraint, finishes after ``cap``; with *fails* both raise, ``cap`` first."""
    real = assembly.Assembly._build_constraint

    def slowed(self, name, c):
        if name == 'balance':
            time.sleep(0.3)
        if fails:
            raise SpecsolveError(f'{name} failed')
        return real(self, name, c)

    monkeypatch.setattr(assembly.Assembly, '_build_constraint', slowed)


class TestConstraintsBuiltAtOnce:
    def test_rows_are_numbered_in_build_order(self, monkeypatch):
        _first_finishes_last(monkeypatch)
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            starts = {name: held.start for name, held in model._built.constraints.items()}
        assert starts == {'balance': 0, 'cap': 3}, 'balance holds the first three rows though cap finished first'

    def test_the_diagnostics_list_constraints_in_build_order(self, monkeypatch):
        _first_finishes_last(monkeypatch)
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            listed = model.diagnostics().coefficient_range.get_column('constraint').to_list()
        assert listed == ['balance', 'cap'], 'build order, not the order the constraints finished in'

    def test_the_first_error_in_build_order_is_raised(self, monkeypatch):
        _first_finishes_last(monkeypatch, fails=True)
        with pytest.raises(SpecsolveError, match='balance failed'):
            sps.build(TIMINGS_SPEC, TIMINGS_DATA)
