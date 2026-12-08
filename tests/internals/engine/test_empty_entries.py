"""An entry that holds nothing, as most of PyPSA's do on any one network, is not queried and changes no model, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

import specsolve as sps
from specsolve import _api, _encoding
from specsolve._engine import assumptions, conditions, indices, queries, specialize
from specsolve._names import COL, ROW
from tests.fixtures import raw_of
from tests.models import (
    EMPTY_ENTRIES_EVERYWHERE_PARAMETERS,
    EMPTY_ENTRIES_EVERYWHERE_SOURCES,
    EMPTY_ENTRIES_SOURCES,
    EMPTY_ENTRIES_SPEC,
    EMPTY_ENTRIES_TABLED_SOURCES,
    EMPTY_ENTRIES_TABLED_SPEC,
)

if TYPE_CHECKING:
    from pathlib import Path

#: `e` with labels and `size` over them, so `y`, `over_nothing` and `sized` hold rows.
GROWN = {'e': ['p', 'q'], 'size': pl.DataFrame({'e': ['p', 'q'], 'value': [0.5, 0.25]})}


def _wrote_the_same(tmp_path: Path, first: tuple, second: tuple) -> bool:
    sps.write(*first, tmp_path / 'first.lp')
    sps.write(*second, tmp_path / 'second.lp')
    return (tmp_path / 'first.lp').read_text() == (tmp_path / 'second.lp').read_text()


class TestAnEntryThatHoldsNoRow:
    """An entry that holds nothing is not queried, and the model is the one without it."""

    def test_entries_that_hold_no_row_are_not_queried_and_write_the_model_without_them(self, spy, tmp_path):
        """A constraint over an empty dimension or whose `where` admits nothing, a variable and an assumption over one."""
        constraints = spy(
            queries.QueryBuilder,
            'expression',
            lambda s, e, what, **k: what.split("'")[1] if "constraint '" in what else None,
        )
        variables = spy(queries.QueryBuilder, 'bounds', lambda self, table, name, v: name)
        indexed = spy(indices, 'table', lambda scope, dims, *args, **kwargs: tuple(dims))
        assumed = spy(assumptions, 'narrowed', lambda scope, dims, where: tuple(dims))
        without = EMPTY_ENTRIES_SPEC | {
            'constraints': {'live': EMPTY_ENTRIES_SPEC['constraints']['live']},
            'assumptions': {},
        }
        assert _wrote_the_same(tmp_path, (EMPTY_ENTRIES_SPEC, EMPTY_ENTRIES_SOURCES), (without, EMPTY_ENTRIES_SOURCES))
        assert set(constraints) == {'live'}, 'only `live` holds a row, and it alone is queried'
        assert set(variables) == {'x'}, 'only `x` holds a column, and its bounds alone are queried'
        assert ('e',) not in indexed, 'an entry over a dimension without a label is indexed without a query'
        assert not [dims for dims in assumed if 'e' in dims], 'an assumption over `e` is not read'
        assert sps.solve(EMPTY_ENTRIES_SPEC, EMPTY_ENTRIES_SOURCES).objective == pytest.approx(2.0), (
            'each x is capped at 1 by `live` alone'
        )

    @pytest.mark.parametrize(('first', 'then'), [
        pytest.param(EMPTY_ENTRIES_SOURCES, EMPTY_ENTRIES_SOURCES | GROWN, id='a-dimension-gains-labels'),
        pytest.param(EMPTY_ENTRIES_SOURCES | GROWN, EMPTY_ENTRIES_SOURCES, id='a-dimension-loses-its-labels'),
        pytest.param(EMPTY_ENTRIES_SOURCES, EMPTY_ENTRIES_SOURCES | {'cap': [200.0, 3.0]}, id='a-where-gains-a-row'),
    ])  # fmt: skip
    def test_an_update_across_what_holds_no_row_is_the_model_a_fresh_build_gives(self, tmp_path: Path, first, then):
        """A skip is decided on the data a build reads, so `update` decides it again, even where only numbers moved."""
        with sps.build(EMPTY_ENTRIES_SPEC, first) as model:
            model.update(then)
            model.write(tmp_path / 'updated.lp')
        sps.write(EMPTY_ENTRIES_SPEC, then, tmp_path / 'fresh.lp')
        updated, fresh = ((tmp_path / f'{n}.lp').read_text() for n in ('updated', 'fresh'))
        assert updated == fresh, 'the update kept a skip that its new data undoes'

    @pytest.mark.parametrize(
        ('where', 'read'),
        [pytest.param(None, [], id='without-a-where'), pytest.param('on', [('g',)], id='with-a-where-read-once')],
    )
    def test_a_constraint_is_indexed_inside_its_presences_and_reads_its_where_once(self, spy, where, read):
        """`limit` has a row at one of four coordinates, so `capped` keeps one, and indexing its product first built four."""
        unnarrowed = spy(indices, 'table', lambda s, dims, where, index, start, presences=(): (
            tuple(dims) if index == ROW and where is None and not presences else None))  # fmt: skip
        reads = spy(indices, 'narrowed', lambda scope, dims, where: tuple(dims) if where is not None else None)
        capped = {'dims': ['g', 'h'], 'expression': 'z <= limit'} | ({'where': where} if where else {})
        spec = raw_of("""
        dimensions: {g: {}, h: {}}
        parameters: {limit: {dims: [g, h], missing: absent}, 'on': {dims: [g], dtype: bool}}
        variables: {z: {dims: [g, h], bounds: {lower: 0}}}
        objective: {sense: maximize, expression: sum(z)}
        """) | {'constraints': {'capped': capped}}
        limit = pl.DataFrame({'g': ['a'], 'h': ['p'], 'value': [4.0]})
        sources = {'g': ['a', 'b'], 'h': ['p', 'q'], 'limit': limit, 'on': [True, False]}
        with sps.build(spec, sources) as model:
            assert model.metrics().rows == 1, '`limit` has one row, so `capped` keeps one'
        assert not unnarrowed, f'`capped` was indexed over its full product {unnarrowed} before its presences'
        assert reads == read, f'`capped` read its `where` over {reads}'

    def test_entries_without_a_row_share_one_empty_table_and_their_parameters_are_not_checked(self, spy):
        """PyPSA's spec has hundreds of entries without a row, and an empty table or a check for each was a fixed cost each."""
        built = spy(indices, 'nothing', lambda scope, dims, index: (tuple(sorted(dims)), index))
        checked = spy(_encoding, '_coordinate_positions', lambda dims, *args: dims)
        variables = {**EMPTY_ENTRIES_TABLED_SPEC['variables'], 'y': {'dims': ['g', 'e'], 'bounds': {'lower': 0}}}
        constraints = {f'unlabelled_{i}': {'dims': ['g', 'e'], 'expression': 'y >= 0'} for i in range(3)}
        spec = {**EMPTY_ENTRIES_TABLED_SPEC, 'variables': variables, 'constraints': constraints}
        sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES).close()
        assert built == [(('e', 'g'), COL), (('e', 'g'), ROW)], 'one empty table per dimensions and index column'
        assert checked == [('g',)], '`flag` and `on` arrive with no row, so only `cap` has coordinates to refuse'


class TestAWhereTheDataSettles:
    """A condition that admits nothing, or everything, is decided without building what it would filter."""

    @pytest.mark.parametrize(('where', 'rows', 'indexed', 'joins'), [
        pytest.param('flag', 0, [], [], id='a-parameter-without-a-row'),
        pytest.param('cap > 3', 0, [], [0], id='a-comparison-no-row-passes'),
        pytest.param('flagged', 0, [], [], id='a-named-condition-read-as-its-body'),
        pytest.param('cap > 1 AND flag', 0, [], [0], id='one-condition-of-an-and'),
        pytest.param('flag OR cap > 3', 0, [], [0], id='both-sides-of-an-or'),
        pytest.param('count(on, over=e) > 0', 0, [], [], id='a-count-along-a-dimension-without-a-label'),
        pytest.param('NOT flag', 6, [], [], id='a-negation-of-a-parameter-without-a-row-admits-every-row'),
        pytest.param('flag OR cap > 2', 3, [('g',)], [0], id='an-or-one-side-of-which-admits-rows'),
        pytest.param('count(on, over=e) == 0', 6, [], [], id='a-count-along-nothing-that-holds'),
        pytest.param('count(on, over=e) < 1', 6, [], [], id='fewer-than-one-along-nothing'),
        pytest.param('cap > 2', 3, [('g',)], [0], id='a-comparison-one-label-passes-without-a-join-#2132'),
        pytest.param('active', 6, [], [0], id='a-flag-true-everywhere-is-dropped'),
        pytest.param('partly', 5, [('g', 't')], [0], id='a-flag-false-somewhere-is-kept'),
        pytest.param('level', 1, [('g', 't')], [0], id='a-filled-parameter-holds-only-where-given'),
        pytest.param('cap > 2 AND active', 3, [('g',)], [0, 0], id='the-rest-of-an-and-is-kept'),
        pytest.param('filled', 1, [('g', 't')], [1], id='a-filled-parameter-joins-the-rows-it-was-given'),
        pytest.param('unset != 1', 6, [], [], id='no-row-and-the-missing-value-passes-fuzz-441'),
        pytest.param('level < 1', 5, [('g', 't')], [0], id='every-row-fails-and-the-missing-value-passes-fuzz-884'),
    ])  # fmt: skip
    def test_a_where_the_data_settles_is_decided_without_its_product(self, spy, where, rows, indexed, joins):
        """The flag's own table, a count along nothing, or a condition true everywhere decides an entry before it is indexed."""
        tables = spy(indices, 'table', lambda scope, dims, where, *a, **k: where and tuple(sorted(where.dims)))
        counted = spy(conditions, '_counted', lambda scope, p, alias: p.over)
        plans = spy(
            specialize, 'passing', lambda query, *a: query.explain(optimized=False).count('JOIN:'), returned=True
        )
        parameters = raw_of("""
        partly: {dims: [g, t], dtype: bool}
        filled: {dims: [g, t], missing: 3.0}
        unset: {dims: [g, t], missing: 0.0}
        """)
        gated = {'dims': ['g', 't'], 'where': where, 'bounds': {'lower': 0, 'upper': 1}}
        spec = EMPTY_ENTRIES_TABLED_SPEC | {
            'parameters': EMPTY_ENTRIES_EVERYWHERE_PARAMETERS | parameters,
            'variables': EMPTY_ENTRIES_TABLED_SPEC['variables'] | {'gated': gated},
            'constraints': {'probe': {'dims': ['g', 't'], 'where': where, 'expression': 'x >= 0'}},
            'objective': {'sense': 'maximize', 'expression': 'sum(x) + sum(gated)'},
        }
        sources = EMPTY_ENTRIES_EVERYWHERE_SOURCES | {
            'partly': EMPTY_ENTRIES_EVERYWHERE_SOURCES['active'].with_columns(value=pl.Series([True] * 5 + [False])),
            'filled': EMPTY_ENTRIES_EVERYWHERE_SOURCES['level'],
            'unset': pl.DataFrame(schema={'g': pl.String, 't': pl.Int64, 'value': pl.Float64}),
        }
        with sps.build(spec, sources) as model:
            metrics = model.metrics()
        assert (metrics.columns, metrics.rows) == (6 + rows, rows), f'`{where}` admits {rows} of the 6 of each entry'
        assert tables == 2 * indexed, f'`gated` and `probe` each indexed over {tables}, what is left of `{where}`'
        assert not counted, f'counted over {counted}, a dimension without a label, with a query'
        assert plans == joins, f'counting `{where}` took {plans} joins'


class TestAssumptions:
    @pytest.mark.parametrize(('where', 'refused'), [
        pytest.param('flag', False, id='a-where-that-admits-nothing-is-not-read'),
        pytest.param('cap > 2', True, id='a-where-that-admits-a-unit-is-still-checked-there'),
    ])  # fmt: skip
    def test_an_assumption_is_read_only_where_its_where_admits_a_coordinate(self, spy, where, refused):
        """`cap > 10` fails at every unit, so the data is refused exactly where the `where` admits one."""
        spec = {**EMPTY_ENTRIES_TABLED_SPEC, 'assumptions': {'large': {'holds': 'cap > 10', 'where': where}}}
        read = spy(assumptions, 'narrowed')
        if refused:
            with pytest.raises(sps.errors.DataError, match='large'):
                sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES)
            return
        sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES).close()
        assert not read, f'`{where}` admits no unit, yet `large` was read over {read}'

    def test_a_build_with_assumptions_attaches_once_and_reads_a_shared_atom_once(self, spy):
        """The assumptions are checked on the attach the build times, and specialize their `where` with the entries."""
        attached = spy(_api, 'attach')
        reads = spy(specialize, 'passing')
        spec = EMPTY_ENTRIES_TABLED_SPEC | raw_of("""
        constraints: {probe: {dims: [g, t], where: cap > 2, expression: x >= 0}}
        assumptions: {positive: {holds: cap > 0, where: cap > 2}}
        """)
        with sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES) as model:
            assert model.metrics().attach_seconds > 0, 'the one attach of a build with assumptions is timed'
        assert len(attached) == 1, f'the sources were attached {len(attached)} times in one build'
        assert len(reads) == 1, f'`cap > 2` was read {len(reads)} times for one build'
