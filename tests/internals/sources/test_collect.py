"""How a table is materialised: joins in the order specsolve wrote them, a coordinate product in index order, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve import _collect as collect
from specsolve._collect import collected
from specsolve._engine import assembly
from specsolve._engine.scope import Scope, position_column
from tests.models import TIMINGS_DATA, TIMINGS_SPEC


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
        spec = {
            'dimensions': {'a': {'dtype': 'int'}, 'b': {'dtype': 'int'}},
            'variables': {'x': {'dims': ['a', 'b']}},
            'objective': {'sense': 'minimize', 'expression': 'sum(x)'},
        }
        with sps.build(spec, {'a': list(range(2)), 'b': list(range(50))}) as model:
            built = model._built
            product = Scope(built.program, built.attached, built.variables).product(('a', 'b')).pipe(collected)
        positions = product.select(position_column('a'), position_column('b')).rows()
        assert positions == sorted(positions), 'row-major: `a` varies slowest'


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


def _build_wide() -> None:
    """A constraint over dimensions no variable spans: four labels on each of two reach 8 columns and 16 rows."""
    labels = ['p', 'q', 'r', 's']
    sps.build(
        {
            'dimensions': {'a': {'dtype': 'str'}, 'b': {'dtype': 'str'}},
            'parameters': {'c': {'dims': ['a', 'b']}},
            'variables': {'x': {'dims': ['a']}, 'y': {'dims': ['b']}},
            'constraints': {'cap': {'dims': ['a', 'b'], 'expression': 'x + y <= c'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x) + sum(y)'},
        },
        {
            'a': labels,
            'b': labels,
            'c': pl.DataFrame({'a': [a for a in labels for _ in labels], 'b': labels * 4, 'value': 1.0}),
        },
    )


class TestTheConstraintsOfOneCollect:
    @pytest.mark.parametrize(
        ('reach', 'shares'),
        [
            pytest.param(6, [2], id='both-within-the-reach'),
            pytest.param(5, [1, 1], id='the-second-would-pass-the-reach'),
            pytest.param(2, [1, 1], id='each-past-the-reach-on-its-own'),
        ],
    )
    def test_constraints_are_read_in_one_collect_while_their_rows_stay_within_the_reach(
        self, monkeypatch, reach, shares
    ):
        """Constraints read in one collect hold their joins in memory side by side: 24 of 200,000 rows each peaked at 1.5 GB so and at 0.85 GB one at a time (#2308)."""
        monkeypatch.setattr(assembly, 'IN_MEMORY_REACH', reach)
        real, read = assembly.Assembly._constant_and_coefficients, []

        def counted(self, name, *entry):
            read.append(name)
            return (yield from real(self, name, *entry))

        def recording(generators):
            before = len(read)
            answered = attempted(generators)
            sizes.append(len(read) - before)
            return answered

        attempted, sizes = assembly.attempted, []
        monkeypatch.setattr(assembly.Assembly, '_constant_and_coefficients', counted)
        monkeypatch.setattr(assembly, 'attempted', recording)
        with sps.build(TIMINGS_SPEC, TIMINGS_DATA) as model:
            assert model.metrics().rows == 6, 'two constraints of three rows each'
        assert [size for size in sizes if size] == shares, f'the constraints read per collect at a reach of {reach}'


class TestTheEngineACollectRunsOn:
    @pytest.mark.parametrize(
        'read_again', [pytest.param(False, id='in-a-build'), pytest.param(True, id='read-again-by-an-update')]
    )
    def test_the_bounds_are_collected_in_memory(self, monkeypatch, read_again):
        """polars 2.0 streams the bounds' ordered join 4.6 to 5.5 times slower than it runs it in memory (#1857)."""
        monkeypatch.setattr(assembly, 'IN_MEMORY_REACH', 0)
        spec = {
            'dimensions': {'t': {'dtype': 'int'}},
            'parameters': {'cap': {'dims': ['t']}},
            'variables': {'p': {'dims': ['t'], 'bounds': {'lower': 0, 'upper': 'cap'}}},
            'objective': {'sense': 'maximize', 'expression': 'sum(p)'},
        }
        cap = pl.DataFrame({'t': [0, 1, 2], 'value': [1.0, 2.0, 3.0]})
        engines: dict[tuple[str, ...], set[str]] = {}
        original = pl.collect_all

        def recording(tables, **kwargs):
            for table in tables:
                engines.setdefault(tuple(table.collect_schema().names()), set()).add(kwargs.get('engine'))
            return original(tables, **kwargs)

        monkeypatch.setattr(pl, 'collect_all', recording)
        with sps.build(spec, {'t': [0, 1, 2], 'cap': cap}) as model:
            if read_again:
                engines.clear()
                model.update({'cap': cap.with_columns(pl.col('value') * 2)})
                assert model._built.tables.cols.get_column('ub').to_list() == [2.0, 4.0, 6.0], 'the bound was read'
        bounds = {names: named for names, named in engines.items() if 'ub' in names}
        assert bounds, f'no collect read a bound: {engines}'
        assert set().union(*bounds.values()) == {'in-memory'}, f'a bounds collect left the engine to polars: {bounds}'

    def test_a_small_model_is_read_and_built_on_the_in_memory_engine(
        self, engines, dispatch_yaml, dispatch_table_inputs
    ):
        """polars 2.0's streaming engine costs a fixed time per query, which is most of a small model's build."""
        sps.build(dispatch_yaml, dispatch_table_inputs)
        assert engines, 'the build collected something'
        assert set(engines) == {'in-memory'}, (
            f'{engines.count("auto")} of {len(engines)} collects left the engine to polars'
        )

    def test_a_collect_after_a_build_is_left_to_polars_again(self, engines, dispatch_yaml, dispatch_table_inputs):
        """A block hands the engine back on exit, so the caller's own query after a small build is polars' choice."""
        sps.build(dispatch_yaml, dispatch_table_inputs)
        collected(pl.LazyFrame({'probe': [0]}))
        assert engines[-1] == 'auto', 'the query after the build still named the in-memory engine'

    @pytest.mark.parametrize(
        ('limit', 'spec', 'left_to_polars'),
        [
            pytest.param(0, 'dispatch', True, id='columns-over-the-limit'),
            pytest.param(15, 'wide', True, id='rows-over-the-limit'),
            pytest.param(16, 'wide', False, id='rows-at-the-limit'),
        ],
    )
    def test_the_reach_against_the_limit_decides_the_build_engine(
        self, engines, monkeypatch, limit, spec, left_to_polars, dispatch_yaml, dispatch_table_inputs
    ):
        """Above `IN_MEMORY_REACH` polars chooses the engine and at it memory does, rows counting as columns do."""
        monkeypatch.setattr(assembly, 'IN_MEMORY_REACH', limit)
        if spec == 'dispatch':
            sps.build(dispatch_yaml, dispatch_table_inputs)
        else:
            _build_wide()
        if left_to_polars:
            assert 'auto' in engines, 'the build left its engine to polars'
        else:
            assert set(engines) == {'in-memory'}, (
                f'{engines.count("auto")} of {len(engines)} collects left the engine to polars at the limit'
            )
