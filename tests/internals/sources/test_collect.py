"""How a table is materialised: joins in the order specsolve wrote them, a coordinate product in index order, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

from dataclasses import replace

import polars as pl
import pytest
from mathspec import override, to_spec

import specsolve as sps
from specsolve import _collect as collect
from specsolve._api import attach_sources
from specsolve._collect import collected, collected_groups
from specsolve._engine import assembly
from specsolve._engine.scope import Scope
from specsolve._names import InternalColumn
from specsolve._sources import as_sources
from tests.helpers import named_spec
from tests.models import DISPATCH_YAML, dispatch_table_inputs


def _shift_shaped(snapshots: int, stores: int) -> pl.LazyFrame:
    """A constraint's rows joined to a variable moved one snapshot along, as a cyclic ``shift`` builds it."""
    keys = pl.DataFrame(
        {
            'snapshot': [s for s in range(snapshots) for _ in range(stores)],
            'store': [f's{k}' for _ in range(snapshots) for k in range(stores)],
        }
    )
    positions = pl.DataFrame({'snapshot': range(snapshots), 'position': range(snapshots)}).lazy()
    moved = (
        keys.with_row_index('col_index')
        .lazy()
        .join(positions.rename({'position': 'position_in'}), on='snapshot')
        .with_columns(((pl.col('position_in') + 1) % snapshots).alias('position_out'))
        .drop('snapshot', 'position_in')
        .join(positions.rename({'position': 'position_out'}), on='position_out')
        .drop('position_out')
    )
    return keys.with_row_index('row').lazy().join(moved, on=['snapshot', 'store']).select('row', 'col_index')


@pytest.fixture
def engines(monkeypatch) -> list[str]:
    """Every engine a collect of specsolve's names, in the order it named them.

    The engine is read where specsolve picks it rather than off polars' own
    ``collect``: polars 1.x runs an eager ``DataFrame.select`` as a lazy collect
    that names no engine, and in memory whatever it names.
    """
    named: list[str] = []
    original = collect._engine

    def recording() -> str:
        named.append(original())
        return named[-1]

    monkeypatch.setattr(collect, '_engine', recording)
    return named


@pytest.fixture
def engines_of(monkeypatch, engines) -> dict[str, set[str]]:
    """The engines the collects of each variable, constraint and objective of a build name."""
    by_entry: dict[str, set[str]] = {}
    original = assembly.Assembly._timed

    def recording(self, step, entry, *args):
        before = len(engines)
        try:
            return original(self, step, entry, *args)
        finally:
            by_entry[entry or step] = set(engines[before:])

    monkeypatch.setattr(assembly.Assembly, '_timed', recording)
    return by_entry


def _build_dispatch() -> None:
    """144 columns, summed by a constraint of 48 rows and by the objective."""
    sps.build(DISPATCH_YAML, dispatch_table_inputs())


def _build_wide() -> None:
    """A constraint over dimensions no variable spans: four labels on each of two reach 8 columns and 16 rows."""
    labels = ['p', 'q', 'r', 's']
    sps.build(
        named_spec(
            'over_g',
            {
                'dimensions': {'b': {'dtype': 'str'}},
                'parameters': {'c': {'dims': ['g', 'b']}},
                'variables': {'y': {'dims': ['b']}},
                'constraints': {'cap': {'dims': ['g', 'b'], 'expression': 'x + y <= c'}},
            },
        ),
        {
            'g': labels,
            'b': labels,
            'c': pl.DataFrame({'g': [g for g in labels for _ in labels], 'b': labels * 4, 'value': 1.0}),
        },
    )


class TestContract:
    class TestTheEngineACollectRunsOn:
        def test_a_small_model_is_read_and_built_on_the_in_memory_engine(self, engines):
            """polars 2.0's streaming engine costs a fixed time per query, which is most of a small model's build."""
            sps.build(DISPATCH_YAML, dispatch_table_inputs())
            assert engines, 'the build collected something'
            assert set(engines) == {'in-memory'}, (
                f'{engines.count("auto")} of {len(engines)} collects left the engine to polars'
            )

        def test_a_collect_after_a_build_is_left_to_polars_again(self, engines):
            """A block hands the engine back on exit, so the caller's own query after a small build is polars' choice."""
            sps.build(DISPATCH_YAML, dispatch_table_inputs())
            collected(pl.LazyFrame({'probe': [0]}))
            assert engines[-1] == 'auto', 'the query after the build still named the in-memory engine'

        @pytest.mark.parametrize(
            ('limit', 'build', 'left_to_polars'),
            [
                pytest.param(16, _build_wide, set(), id='every-entry-within-the-limit'),
                pytest.param(15, _build_wide, {'cap'}, id='one-constraint-over-the-limit'),
                pytest.param(3, _build_wide, {'x', 'y', 'cap', 'objective'}, id='every-entry-over-the-limit'),
                pytest.param(
                    100,
                    _build_dispatch,
                    {'p', 'power_balance', 'objective'},
                    id='few-rows-over-a-variable-past-the-limit',
                ),
            ],
        )
        def test_each_entry_is_built_on_the_engine_its_own_size_picks(
            self, engines_of, monkeypatch, limit, build, left_to_polars
        ):
            """A small entry of a large model pays the streaming engine's fixed time per query for nothing (#2541)."""
            monkeypatch.setattr(collect, 'IN_MEMORY_REACH', limit)
            build()
            assert {entry for entry, engines in engines_of.items() if 'auto' in engines} == left_to_polars, (
                f'an entry is left to polars where it, or a variable it reads, is over the limit: {engines_of}'
            )

        def test_the_sources_are_read_and_attached_in_memory_whatever_the_size_of_the_model(self, engines):
            """Each source is read whole, so streaming it saves no memory (#2541)."""
            program = to_spec(override(DISPATCH_YAML, [{'parameters': {'load': {'missing': 0}}}])).program
            attach_sources(program, as_sources(program, dispatch_table_inputs()))
            assert set(engines) == {'in-memory'}, (
                f'{engines.count("auto")} of {len(engines)} collects left the engine to polars'
            )

        @pytest.mark.parametrize(
            ('limit', 'engine'),
            [pytest.param(4, 'auto', id='over-the-limit'), pytest.param(10**6, 'in-memory', id='within-it')],
        )
        def test_a_small_model_s_answer_is_read_on_the_in_memory_engine(self, engines, monkeypatch, limit, engine):
            """A read left to polars costs its fixed time per query, which is most of reading a small table (#2506)."""
            solved = sps.solve(DISPATCH_YAML, dispatch_table_inputs())
            monkeypatch.setattr(collect, 'IN_MEMORY_REACH', limit)
            engines.clear()
            solved.primal('p')
            assert engines == [engine], 'one table read is one collect, on the engine the size of the model picks'

        @pytest.mark.parametrize(
            ('columns', 'rows'), [pytest.param(16, 8, id='more-columns'), pytest.param(8, 16, id='more-rows')]
        )
        def test_an_answer_is_as_large_as_the_columns_or_the_rows_of_its_model(self, columns, rows):
            """A value is read per column and a dual per row, so the longer of the two decides."""
            answer = sps.solve(DISPATCH_YAML, dispatch_table_inputs())._answer
            assert answer.metrics is not None, 'a solve hands back its metrics'
            sized = replace(answer, metrics=answer.metrics._replace(columns=columns, rows=rows))
            assert sized.most_rows == 16, 'the longer of the columns and the rows'

        def test_an_answer_of_unknown_size_is_left_to_polars(self, engines):
            """An answer no solve produced carries no metrics, so nothing says its tables are small."""
            answer = sps.solve(DISPATCH_YAML, dispatch_table_inputs())._answer
            engines.clear()
            replace(answer, metrics=None).in_memory()
            assert set(engines) == {'auto'}, 'every table of the answer is left to polars'

        @pytest.mark.parametrize(
            ('expression', 'rows'),
            [
                pytest.param('sum(p * cost, over=generator)', 144, id='the-columns-of-its-variable'),
                pytest.param('sum(dual(power_balance))', 48, id='the-rows-of-its-dual'),
                pytest.param('sum(load)', 48, id='the-rows-of-its-parameter'),
                pytest.param('load + cost', 144, id='its-own-coordinates'),
            ],
        )
        def test_an_expression_is_evaluated_on_the_engine_its_own_size_picks(
            self, engines, monkeypatch, expression, rows
        ):
            """A small expression of a large model pays the streaming engine's fixed time per query for nothing (#2543)."""
            solved = sps.solve(DISPATCH_YAML, dispatch_table_inputs())
            named = {}
            for limit in (rows, rows - 1):
                monkeypatch.setattr(collect, 'IN_MEMORY_REACH', limit)
                engines.clear()
                solved.evaluate(expression)
                named[limit] = set(engines)
            assert named[rows] == {'in-memory'}, 'an expression at the limit is evaluated in memory'
            assert 'auto' in named[rows - 1], 'an expression over the limit is left to polars'

        @pytest.mark.parametrize(
            ('limit', 'engine'),
            [pytest.param(144, 'in-memory', id='at-the-limit'), pytest.param(143, 'auto', id='over-it')],
        )
        def test_a_start_is_matched_on_the_engine_the_size_of_the_model_picks(
            self, engines, monkeypatch, limit, engine
        ):
            """A start is joined to every column of the model, so the columns decide (#2543)."""
            earlier = sps.solve(DISPATCH_YAML, dispatch_table_inputs(), outputs={'basis'})
            with sps.build(DISPATCH_YAML, dispatch_table_inputs()) as model:
                monkeypatch.setattr(collect, 'IN_MEMORY_REACH', limit)
                engines.clear()
                model.solve(start=earlier)
            assert set(engines) == {engine}, 'the size of the model picks the engine of every collect'

        def test_a_sweep_of_a_small_model_leaves_only_the_cut_of_its_sources_to_polars(self, engines):
            """A sweep reads the whole answer of each slice and evaluates every expression in it (#2543)."""
            spec = override(
                DISPATCH_YAML, [{'expressions': {'spend': {'expression': 'sum(p * cost, over=generator)'}}}]
            )
            sps.solve_over(spec, dispatch_table_inputs(), sps.EachWindow('snapshot', horizon=12, lookahead=0))
            assert engines.count('auto') == 2, (
                'one collect reads the labels of the snapshots, and one checks `load` for others'
            )

        @pytest.mark.parametrize(
            'change',
            [
                pytest.param(lambda load, _: {'load': load.with_columns(pl.col('value') * 0.5)}, id='other-numbers'),
                pytest.param(lambda load, _: {'load': load.filter(pl.col('snapshot') > 0)}, id='a-row-gone'),
                pytest.param(lambda load, _: {'load': load.reverse()}, id='rows-in-another-order'),
                pytest.param(
                    lambda load, snapshot: {'load': load.head(12), 'snapshot': snapshot.head(12)}, id='fewer-labels'
                ),
                pytest.param(
                    lambda load, snapshot: {
                        'load': load.with_columns(pl.col('snapshot') + 1),
                        'snapshot': snapshot.with_columns(pl.col('snapshot') + 1),
                    },
                    id='the-next-window',
                ),
            ],
        )
        def test_an_update_of_a_small_model_leaves_no_collect_to_polars(self, engines, change):
            """Encoding, comparing and relabelling the new data are queries of their own, beside the build's (#2506)."""
            inputs = dispatch_table_inputs()
            spec = override(DISPATCH_YAML, [{'parameters': {'load': {'missing': 0}}}])
            with sps.build(spec, inputs) as model:
                engines.clear()
                model.update(change(inputs['load'], inputs['snapshot']))
            assert engines, 'the update collected something'
            assert set(engines) == {'in-memory'}, (
                f'{engines.count("auto")} of {len(engines)} collects left the engine to polars'
            )


class TestEdgeCases:
    class TestTheOrderATableIsCollectedIn:
        def test_a_join_runs_in_the_order_it_was_written(self, monkeypatch):
            """polars reorders joins by cost unless told not to, and here would run one keyed on ``store`` alone first."""
            plans = []
            original = pl.LazyFrame.collect

            def recording(self, *args, **kwargs):
                plans.append(self.explain(optimizations=kwargs.get('optimizations', pl.QueryOptFlags())))
                return original(self, *args, **kwargs)

            monkeypatch.setattr(pl.LazyFrame, 'collect', recording)
            assert collected(_shift_shaped(50, 4)).height == 200, 'one row per (snapshot, store)'

            keyed = [line.strip() for line in plans[-1].splitlines() if 'LEFT PLAN ON' in line]
            assert keyed[0] == 'LEFT PLAN ON: [col("snapshot"), col("store")]', (
                f'the outermost join is the one written last, on both keys; polars ran {keyed}'
            )

        def test_a_coordinate_product_arrives_in_index_order(self):
            """The streaming engine picks which side of a cross join it buffers, yet a solver index is row-major."""
            with sps.build(named_spec('over_g_t'), {'g': ['a', 'b'], 't': list(range(50))}) as model:
                built = model._built
                product = (
                    Scope(built.attached.program, built.attached, built.variables).product(('g', 't')).pipe(collected)
                )
            positions = product.select(InternalColumn.POSITION.of('g'), InternalColumn.POSITION.of('t')).rows()
            assert positions == sorted(positions), 'row-major: `g` varies slowest'

        def test_tables_asked_for_in_groups_come_back_in_those_groups(self, monkeypatch):
            """One pass answers every group, and each answer goes back to the group and the place it was asked in."""
            passes = []
            original = pl.collect_all

            def recording(tables, **kwargs):
                passes.append(len(tables))
                return original(tables, **kwargs)

            monkeypatch.setattr(pl, 'collect_all', recording)
            ones, none, pair = collected_groups(
                [pl.LazyFrame({'a': [1]})], [], [pl.LazyFrame({'b': [2]}), pl.LazyFrame({'c': [3]})]
            )
            assert passes == [3], 'the three tables of the three groups are collected in one pass'
            assert [table.columns for table in ones] == [['a']], 'the first group holds its one table'
            assert not none, 'a group that asked for nothing holds nothing'
            assert [table.columns for table in pair] == [['b'], ['c']], (
                'the last group holds its two, in the order asked'
            )

    class TestTheEngineACollectRunsOn:
        def test_the_bounds_are_collected_in_memory(self, monkeypatch):
            """Streaming them is faster on some models above the limit and slower on others, so they keep one engine (#2541)."""
            monkeypatch.setattr(collect, 'IN_MEMORY_REACH', 0)
            engines = {}
            original = pl.LazyFrame.collect

            def recording(self, *args, **kwargs):
                engines.setdefault(tuple(self.collect_schema().names()), set()).add(kwargs.get('engine'))
                return original(self, *args, **kwargs)

            monkeypatch.setattr(pl.LazyFrame, 'collect', recording)
            sps.solve(DISPATCH_YAML, dispatch_table_inputs())
            assert engines[(InternalColumn.COL, InternalColumn.LB, InternalColumn.UB)] == {'in-memory'}, (
                f'every bounds collect names the in-memory engine: {engines}'
            )
