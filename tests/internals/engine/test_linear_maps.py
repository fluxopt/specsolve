"""What an update finds out about a model is there for the next one, and is not taken on trust.

The answers of both are a fresh build's, which ``tests/test_update.py`` holds.
"""

from __future__ import annotations

from dataclasses import replace

import polars as pl
import pytest

import specsolve as sps
from specsolve import _collect
from specsolve._engine.assembly import Assembly
from tests.helpers import named_spec
from tests.models import UPDATE_FORMULAS


class TestContract:
    class TestALaterUpdateDoesLess:
        @pytest.mark.parametrize(
            ('labels', 'price'),
            [
                pytest.param(lambda step: 'abc', lambda step: 1.0 + step, id='new-numbers'),
                pytest.param(lambda step: 'abcdef'[: 3 + step], lambda step: 1.0, id='a-label-more-each-time'),
                pytest.param(lambda step: 'abcdef'[step : step + 3], lambda step: 1.0 + step, id='a-window-that-moves'),
            ],
        )
        def test_it_runs_fewer_queries_than_the_first_one_of_its_kind(self, monkeypatch, labels, price):
            """The first finds out where the numbers are, or builds a model of the added labels, which the ones after it use again."""
            spec = named_spec(
                'over_g',
                {
                    'parameters': {'price': {'dims': ['g']}},
                    'constraints': {'enough': {'dims': ['g'], 'expression': 'price * x >= 1'}},
                },
            )
            engine, queries = _collect._engine, []
            monkeypatch.setattr(_collect, '_engine', lambda: queries.append(1) or engine())

            def given(step: int) -> dict[str, pl.DataFrame]:
                g = pl.DataFrame({'g': [*labels(step)]})
                return {'g': g, 'price': g.with_columns(value=pl.lit(price(step)))}

            ran = []
            with sps.build(spec, given(0)) as model:
                for step in (1, 2, 3):
                    queries.clear()
                    model.update(given(step))
                    ran.append(len(queries))
            assert ran[2] < ran[0], f'the three updates ran {ran} queries'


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
