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
            'labels',
            [
                pytest.param(lambda step: 'abc', id='new-numbers'),
                pytest.param(lambda step: 'abcdef'[step : step + 3], id='a-window-that-moves'),
            ],
        )
        def test_it_runs_fewer_queries_than_the_first_one_of_its_kind(self, monkeypatch, labels):
            """The first finds out where each number is, which the ones after it use again."""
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
                return {'g': g, 'price': g.with_columns(value=pl.lit(1.0 + step))}

            ran = []
            with sps.build(spec, given(0)) as model:
                for step in (1, 2, 3):
                    queries.clear()
                    model.update(given(step))
                    ran.append(len(queries))
            assert ran[2] < ran[0], f'the three updates ran {ran} queries'

        def test_an_entry_built_at_no_coordinate_is_not_read(self, monkeypatch):
            """`never` reads the price that changes and has no row, so it has no number to give."""
            spec = named_spec(
                'over_g',
                {
                    'parameters': {'price': {'dims': ['g']}, 'on': {'dims': ['g'], 'dtype': 'bool'}},
                    'constraints': {
                        'enough': {'dims': ['g'], 'expression': 'price * x >= 1'},
                        'never': {'dims': ['g'], 'where': 'on', 'expression': 'price * x >= 2'},
                    },
                },
            )
            g, read, real = pl.DataFrame({'g': [*'abc']}), [], Assembly.entry_map
            monkeypatch.setattr(
                Assembly, 'entry_map', lambda self, key, *args: read.append(key) or real(self, key, *args)
            )
            price = g.with_columns(value=pl.lit(1.0))
            with sps.build(spec, {'g': g, 'price': price, 'on': g.with_columns(value=pl.lit(False))}) as model:
                model.update({'price': price.with_columns(value=pl.lit(2.0))})
            assert read == [('constraint', 'enough')], 'the one entry with a number is read for its map'

        def test_a_table_no_changed_parameter_is_in_is_not_written_again(self):
            """`need` is in the constants alone, so the matrix of the build before is the one of this build."""
            spec = named_spec(
                'over_g',
                {
                    'parameters': {'price': {'dims': ['g']}, 'need': {'dims': ['g']}},
                    'constraints': {'enough': {'dims': ['g'], 'expression': 'price * x >= need'}},
                },
            )
            g = pl.DataFrame({'g': [*'abc']})
            price, need = (g.with_columns(value=pl.lit(number)) for number in (2.0, 1.0))
            with sps.build(spec, {'g': g, 'price': price, 'need': need}) as model:
                before = model._built.tables
                now = model.update({'need': price})._built.tables
            assert now.rows is not before.rows, 'the constants are new'
            assert now.matrix is before.matrix, 'no coefficient is written again'

        @pytest.mark.parametrize(
            ('changed', 'own'),
            [
                pytest.param('need', 0, id='a-parameter-in-the-constants-alone'),
                pytest.param('price', 6, id='a-parameter-in-a-coefficient'),
            ],
        )
        def test_the_columns_of_the_model_are_read_only_for_a_parameter_in_a_coefficient(
            self, monkeypatch, changed, own
        ):
            """The first change of a parameter reads the entry for its map, and joins the terms of `x` to the rows only where the map has a coefficient to give: there it needs both, `price * x` and `2 * x`."""
            spec = named_spec(
                'over_g',
                {
                    'parameters': {'price': {'dims': ['g']}, 'need': {'dims': ['g']}},
                    'constraints': {'enough': {'dims': ['g'], 'expression': 'price * x + 2 * x >= need'}},
                },
            )
            read, real = [], Assembly._products

            def counted(self, *args):
                row, one, other, number = real(self, *args)
                read.append(int((one < self.n_cols).sum()))
                return row, one, other, number

            monkeypatch.setattr(Assembly, '_products', counted)
            g = pl.DataFrame({'g': [*'abc']})
            given = {name: g.with_columns(value=pl.lit(number)) for name, number in (('price', 2.0), ('need', 1.0))}
            with sps.build(spec, {'g': g, **given}) as model:
                model.update({changed: given[changed].with_columns(pl.col('value') * 3)})
                assert model._built.maps.keys() == {('constraint', 'enough')}, 'the entry has its map'
            assert read == [own], f'the map of `{changed}` read {read} products of a column of the model, one read'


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
