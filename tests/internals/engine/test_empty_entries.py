"""An entry that holds nothing, as most of PyPSA's do on any one network, is not queried and changes no model, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import polars as pl
import pytest

import specsolve as sps
from specsolve import _encoding
from specsolve._engine import assumptions as _assumptions
from specsolve._engine import conditions, indices, specialize
from specsolve._engine import queries as queries_module
from specsolve._names import COL, ROW
from tests.models import (
    EMPTY_ENTRIES_EVERYWHERE_PARAMETERS,
    EMPTY_ENTRIES_EVERYWHERE_SOURCES,
    EMPTY_ENTRIES_SOURCES,
    EMPTY_ENTRIES_SPEC,
    EMPTY_ENTRIES_TABLED_SOURCES,
    EMPTY_ENTRIES_TABLED_SPEC,
)


def _read(spy) -> dict[str, set]:
    """What one build queried: constraints, variables' bounds, dimensions indexed, and dimensions of assumptions."""
    seen = {
        'constraint': spy(
            queries_module.QueryBuilder,
            'expression',
            lambda self, e, what, **kwargs: what.split("'")[1] if what.startswith("constraint '") else None,
        ),
        'variable': spy(queries_module.QueryBuilder, 'bounds', lambda self, table, name, v: name),
        'indexed': spy(indices, 'table', lambda scope, dims, *args, **kwargs: tuple(dims)),
        'assumption': spy(_assumptions, 'narrowed', lambda scope, dims, where: dims),
    }
    sps.build(EMPTY_ENTRIES_SPEC, EMPTY_ENTRIES_SOURCES).close()
    return {kind: set(noted) for kind, noted in seen.items()} | {
        'assumption': {d for dims in seen['assumption'] for d in dims}
    }


#: `limit` has a row at one of the four coordinates of `g` and `h`, so `capped` holds
#: one row and has no `where` to admit it early.
SPARSE_SPEC = {
    'dimensions': {'g': {}, 'h': {}},
    'parameters': {'limit': {'dims': ['g', 'h'], 'missing': 'absent'}},
    'variables': {'z': {'dims': ['g', 'h'], 'bounds': {'lower': 0}}},
    'constraints': {'capped': {'dims': ['g', 'h'], 'expression': 'z <= limit'}},
    'objective': {'sense': 'maximize', 'expression': 'sum(z)'},
}

SPARSE_SOURCES = {
    'g': ['a', 'b'],
    'h': ['p', 'q'],
    'limit': pl.DataFrame({'g': ['a'], 'h': ['p'], 'value': [4.0]}),
}


#: `e` has no label, so `count(on, over=e)` is 0 at every `g`.
COUNTED_SPEC = {
    'dimensions': {'g': {}, 'e': {}},
    'parameters': {'on': {'dims': ['g', 'e'], 'dtype': 'bool'}},
    'variables': {'x': {'dims': ['g'], 'bounds': {'lower': 0, 'upper': 1}}},
    'objective': {'sense': 'maximize', 'expression': 'sum(x)'},
}

COUNTED_SOURCES = {
    'g': ['a', 'b', 'c'],
    'e': [],
    'on': pl.DataFrame(schema={'g': pl.String, 'e': pl.String, 'value': pl.Boolean}),
}


def _indexed_wheres(spy, spec: dict) -> tuple[int, int, list]:
    """The model's columns and rows, and every `where` the build indexed over its entry's product."""
    indexed = spy(indices, 'table', lambda scope, dims, where, *args, **kwargs: where)
    with sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES) as model:
        metrics = model.metrics()
        return metrics.columns, metrics.rows, indexed


class TestAnEntryThatHoldsNoRow:
    """An entry that holds nothing is not queried, and the model is the one without it."""

    @pytest.mark.parametrize(
        ('kind', 'name'),
        [
            pytest.param('constraint', 'over_nothing', id='a-constraint-over-a-dimension-without-a-label'),
            pytest.param('constraint', 'admits_nothing', id='a-constraint-whose-where-admits-no-row'),
            pytest.param('variable', 'y', id='a-variable-over-a-dimension-without-a-label'),
            pytest.param('indexed', ('e',), id='an-entry-over-a-dimension-without-a-label-is-indexed-without-a-query'),
            pytest.param('assumption', 'e', id='an-assumption-over-a-dimension-without-a-label'),
        ],
    )
    def test_an_entry_that_holds_no_row_is_not_queried(self, spy, kind, name):
        seen = _read(spy)
        assert name not in seen[kind], f'{name} holds no row, yet the build queried it'

    def test_an_entry_that_holds_a_row_is_still_queried(self, spy):
        seen = _read(spy)
        assert seen['constraint'] == {'live'}, 'only `live` holds a row, and it has to be queried'
        assert seen['variable'] == {'x'}, 'only `x` holds a column, and its bounds have to be queried'

    def test_a_constraint_without_a_where_is_indexed_only_inside_its_presences(self, spy):
        """A sparse absence narrows such a constraint, which indexed before its presences would hold its product."""
        unnarrowed = spy(
            indices,
            'table',
            lambda scope, dims, where, index, start, presences=(): (
                tuple(dims) if index == ROW and where is None and not presences else None
            ),
        )
        with sps.build(SPARSE_SPEC, SPARSE_SOURCES) as model:
            assert model.metrics().rows == 1, '`limit` has one row, so `capped` keeps one'
        assert not unnarrowed, (
            f'`capped` was indexed over its full product {unnarrowed} before the presences that narrow it'
        )

    def test_a_constraint_with_a_where_and_presences_reads_its_where_once(self, spy):
        """The `where` indexes the rows, and the presences only narrow them: reading it again to narrow them cost the whole read twice."""
        spec = {
            **SPARSE_SPEC,
            'parameters': {**SPARSE_SPEC['parameters'], 'on': {'dims': ['g'], 'dtype': 'bool'}},
            'constraints': {'capped': {**SPARSE_SPEC['constraints']['capped'], 'where': 'on'}},
        }
        sources = SPARSE_SOURCES | {'on': pl.DataFrame({'g': ['a', 'b'], 'value': [True, False]})}
        read = spy(indices, 'narrowed', lambda scope, dims, where: tuple(dims) if where is not None else None)
        with sps.build(spec, sources) as model:
            assert model.metrics().rows == 1, '`limit` has one row, so `capped` keeps one'
        assert read == [('g',)], f'`capped` read its `where` {len(read)} times, where once indexes it'

    @pytest.mark.parametrize(
        ('where', 'columns'),
        [
            pytest.param('count(on, over=e) > 0', 0, id='more-than-none-admits-no-row'),
            pytest.param('count(on, over=e) == 0', 3, id='exactly-none-admits-every-row'),
            pytest.param('count(on, over=e) < 1', 3, id='fewer-than-one-admits-every-row'),
        ],
    )
    def test_a_count_over_a_dimension_without_a_label_is_zero_without_a_query(self, spy, where, columns):
        """`breakpoint` is empty for most of PyPSA's components, and each curve's assumptions count along it."""
        counted = spy(conditions, '_counted', lambda scope, p, alias: p.over)
        spec = {**COUNTED_SPEC, 'variables': {'x': {**COUNTED_SPEC['variables']['x'], 'where': where}}}
        with sps.build(spec, COUNTED_SOURCES) as model:
            assert model.metrics().columns == columns, (
                f'a count over nothing is 0, so `{where}` holds at {columns} of 3'
            )
        assert not counted, f'counted over {counted}, a dimension without a label, with a query'

    def test_entries_that_hold_no_row_over_the_same_dimensions_share_one_empty_table(self, spy):
        """PyPSA's spec has hundreds of entries without a row, and an empty table for each was a fixed cost each."""
        built = spy(indices, 'nothing', lambda scope, dims, index: (tuple(sorted(dims)), index))
        variables = {**EMPTY_ENTRIES_TABLED_SPEC['variables'], 'y': {'dims': ['g', 'e'], 'bounds': {'lower': 0}}}
        constraints = {f'unlabelled_{i}': {'dims': ['g', 'e'], 'expression': 'y >= 0'} for i in range(3)}
        sps.build(
            {**EMPTY_ENTRIES_TABLED_SPEC, 'variables': variables, 'constraints': constraints},
            EMPTY_ENTRIES_TABLED_SOURCES,
        ).close()
        assert built == [(('e', 'g'), COL), (('e', 'g'), ROW)], (
            f'empty tables were built for {built}, where one per dimensions and index column is enough'
        )

    def test_a_parameter_table_with_no_row_is_not_checked_for_its_coordinates(self, spy):
        """`flag` and `on` arrive with no row, so they have no coordinate to refuse, and `cap` over `g` has rows."""
        checked = spy(_encoding, '_coordinate_positions', lambda dims, *args: dims)
        sps.build(EMPTY_ENTRIES_TABLED_SPEC, EMPTY_ENTRIES_TABLED_SOURCES).close()
        assert checked == [('g',)], f'the coordinates of tables over {checked} were checked, where only cap has a row'


class TestAWhereTheDataSettles:
    """A condition that admits nothing, or everything, is decided without building what it would filter."""

    @pytest.mark.parametrize(
        ('where', 'rows'),
        [
            pytest.param('flag', 0, id='a-parameter-without-a-row'),
            pytest.param('cap > 3', 0, id='a-comparison-no-row-passes'),
            pytest.param('flagged', 0, id='a-named-condition-read-as-its-body'),
            pytest.param('cap > 1 AND flag', 0, id='one-condition-of-an-and'),
            pytest.param('flag OR cap > 3', 0, id='both-sides-of-an-or'),
            pytest.param('count(on, over=e) > 0', 0, id='a-count-along-a-dimension-without-a-label'),
            pytest.param('NOT flag', 6, id='a-negation-of-a-parameter-without-a-row-admits-every-row'),
            pytest.param('flag OR cap > 2', 3, id='an-or-one-side-of-which-admits-rows'),
            pytest.param('count(on, over=e) == 0', 6, id='a-count-along-a-dimension-without-a-label-that-holds'),
            pytest.param('cap > 2', 3, id='a-comparison-one-label-passes-admits-its-rows'),
        ],
    )
    def test_a_where_that_admits_nothing_is_decided_without_its_product(self, spy, where, rows):
        """The flag's own table, or the empty dimension a curve counts along, says an entry holds no row."""
        spec = {
            **EMPTY_ENTRIES_TABLED_SPEC,
            'constraints': {'probe': {'dims': ['g', 't'], 'where': where, 'expression': 'x >= 0'}},
        }
        _, built, indexed = _indexed_wheres(spy, spec)
        assert built == rows, f'`{where}` admits {rows} of the 6 rows of `probe`'
        if not rows:
            assert not indexed, f'`{where}` admits no row, yet `probe` was indexed over its product'

    def test_a_variable_whose_where_one_parameter_empties_is_not_indexed(self, spy):
        variables = {
            **EMPTY_ENTRIES_TABLED_SPEC['variables'],
            'gated': {'dims': ['g', 't'], 'where': 'flag', 'bounds': {'lower': 0}},
        }
        columns, _, indexed = _indexed_wheres(spy, {**EMPTY_ENTRIES_TABLED_SPEC, 'variables': variables})
        assert columns == 6, '`gated` holds no column, so the model has the 6 of `x` alone'
        assert not indexed, '`flag` has no row, yet `gated` was indexed over its product'

    @pytest.mark.parametrize(
        ('where', 'active', 'rows', 'read'),
        [
            pytest.param('active', [True] * 6, 6, [], id='a-flag-true-everywhere-is-dropped'),
            pytest.param('active', [True] * 5 + [False], 5, [('g', 't')], id='a-flag-false-somewhere-is-kept'),
            pytest.param('level', [True] * 6, 1, [('g', 't')], id='a-filled-parameter-holds-only-where-given'),
            pytest.param('cap > 2 AND active', [True] * 6, 3, [('g',)], id='the-rest-of-an-and-is-kept'),
        ],
    )
    def test_a_condition_that_holds_everywhere_is_dropped_from_its_where(self, spy, where, active, rows, read):
        """PyPSA gates nearly every entry on `active`, which holds everywhere without investment periods."""
        spec = {
            **EMPTY_ENTRIES_TABLED_SPEC,
            'parameters': EMPTY_ENTRIES_EVERYWHERE_PARAMETERS,
            'constraints': {'probe': {'dims': ['g', 't'], 'where': where, 'expression': 'x >= 0'}},
        }
        sources = EMPTY_ENTRIES_EVERYWHERE_SOURCES | {
            'active': EMPTY_ENTRIES_EVERYWHERE_SOURCES['active'].with_columns(value=pl.Series(active))
        }
        indexed = spy(
            indices,
            'table',
            lambda scope, dims, where, *a, **k: tuple(sorted(where.dims)) if where is not None else None,
        )
        with sps.build(spec, sources) as model:
            assert model.metrics().rows == rows, f'`{where}` admits {rows} of the 6 rows of `probe`'
        assert indexed == read, f'`probe` was indexed over {indexed}, where what is left of `{where}` reads {read}'

    @pytest.mark.parametrize(
        ('where', 'joins'),
        [
            pytest.param('cap > 2', 0, id='a-comparison'),
            pytest.param('active', 0, id='a-flag'),
            pytest.param('filled', 1, id='a-filled-parameter-joins-the-rows-it-was-given'),
        ],
    )
    def test_an_atom_is_counted_over_its_parameter_without_joining_it_onto_itself(self, monkeypatch, where, joins):
        """Attach counts each atom of a `where` over its parameter's own table, with no join back onto it (#2132)."""
        plans, real = [], specialize.passing

        def planned(scope, atom):
            query = real(scope, atom)
            plans.append(query.explain(optimized=False).count('JOIN:'))
            return query

        monkeypatch.setattr(specialize, 'passing', planned)
        spec = {
            **EMPTY_ENTRIES_TABLED_SPEC,
            'parameters': {**EMPTY_ENTRIES_EVERYWHERE_PARAMETERS, 'filled': {'dims': ['g', 't'], 'missing': 3.0}},
            'constraints': {'probe': {'dims': ['g', 't'], 'where': where, 'expression': 'x >= 0'}},
        }
        sps.build(
            spec, EMPTY_ENTRIES_EVERYWHERE_SOURCES | {'filled': EMPTY_ENTRIES_EVERYWHERE_SOURCES['level']}
        ).close()
        assert plans == [joins], f'counting `{where}` took {plans} joins, where it needs {joins}'


class TestAssumptions:
    @pytest.mark.parametrize(
        ('where', 'refused'),
        [
            pytest.param('flag', False, id='a-where-that-admits-nothing-is-not-read'),
            pytest.param('cap > 2', True, id='a-where-that-admits-a-unit-is-still-checked-there'),
        ],
    )
    def test_an_assumption_is_read_only_where_its_where_admits_a_coordinate(self, spy, where, refused):
        """`cap > 10` fails at every unit, so the data is refused exactly where the `where` admits one."""
        spec = {**EMPTY_ENTRIES_TABLED_SPEC, 'assumptions': {'large': {'holds': 'cap > 10', 'where': where}}}
        read = spy(_assumptions, 'narrowed', lambda scope, dims, where: tuple(dims))
        if refused:
            with pytest.raises(sps.errors.DataError, match='large'):
                sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES)
            return
        sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES).close()
        assert not read, f'`{where}` admits no unit, yet `large` was read over {read}'

    def test_a_build_with_assumptions_attaches_its_sources_once(self, spy):
        """The assumptions are checked on the attach a build reads, rather than on one of their own."""
        from specsolve import _api

        calls = spy(_api, 'attach')
        spec = {**EMPTY_ENTRIES_TABLED_SPEC, 'assumptions': {'capped': {'holds': 'cap > 0'}}}
        sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES).close()
        assert len(calls) == 1, f'the sources were attached {len(calls)} times in one build'

    def test_an_atom_the_assumptions_and_the_build_share_is_read_once(self, spy):
        """The assumptions and the entries specialize their `where` to one read of each atom, made at attach."""
        reads = spy(specialize, 'passing')
        spec = {
            **EMPTY_ENTRIES_TABLED_SPEC,
            'constraints': {'probe': {'dims': ['g', 't'], 'where': 'cap > 2', 'expression': 'x >= 0'}},
            'assumptions': {'positive': {'holds': 'cap > 0', 'where': 'cap > 2'}},
        }
        sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES).close()
        assert len(reads) == 1, f'`cap > 2` was read {len(reads)} times for one build'
