"""A map of the numbers of an entry is asked for the numbers there are, before it gives any.

No model is known whose map is read wrongly, so ``tests/test_update.py`` cannot reach the guard.
"""

from __future__ import annotations

from dataclasses import replace

import polars as pl

import specsolve as sps
from specsolve._engine.assembly import Assembly
from tests.models import UPDATE_FORMULAS


class TestEdgeCases:
    class TestAMapThatIsReadWrongly:
        def test_it_costs_a_build_and_changes_no_answer(self, monkeypatch, tmp_path):
            """The map gives twice the numbers that stand, so it is thrown away and the entry built."""
            real = Assembly.entry_map

            def doubled(self, *args):
                entry_map = real(self, *args)
                if entry_map is None:
                    return None
                maps = {column: replace(m, scale=2 * m.scale) for column, m in entry_map.maps.items()}
                return replace(entry_map, maps=maps)

            monkeypatch.setattr(Assembly, 'entry_map', doubled)
            spec, sources = UPDATE_FORMULAS.inputs
            new = {'need': sources['need'].with_columns(pl.col('value') * 2)}
            with sps.build(spec, sources) as model, sps.build(spec, {**sources, **new}) as fresh:
                got, want = (m.write(tmp_path / 'model.lp').read_text() for m in (model.update(new), fresh))
                assert got == want
                assert not model._built.maps, 'no map was kept'
