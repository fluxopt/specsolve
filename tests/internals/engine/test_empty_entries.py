"""An entry that holds nothing, as most of PyPSA's do on any one network, is not queried and changes no model, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest
from mathspec import override

import specsolve as sps
from specsolve import _encoding
from specsolve._engine import attaching, conditions
from specsolve._engine import queries as queries_module
from specsolve._engine.assembly import Assembly
from specsolve._names import InternalColumn
from tests.helpers import named_spec
from tests.models import (
    EMPTY_ENTRIES_EVERYWHERE,
    EMPTY_ENTRIES_EVERYWHERE_SOURCES,
    EMPTY_ENTRIES_SOURCES,
    EMPTY_ENTRIES_SPEC,
    EMPTY_ENTRIES_TABLED_SOURCES,
    EMPTY_ENTRIES_TABLED_SPEC,
)

if TYPE_CHECKING:
    from mathspec.spec import Spec


def _read(monkeypatch: pytest.MonkeyPatch) -> dict[str, set[str]]:
    """What one build queried: constraints, variables' bounds, dimensions indexed, and dimensions of assumptions."""
    seen: dict[str, set] = {'constraint': set(), 'variable': set(), 'indexed': set(), 'assumption': set()}
    expression, bounds, table, narrowed = (
        queries_module.QueryBuilder.expression,
        queries_module.QueryBuilder.bounds,
        conditions.table,
        attaching.narrowed,
    )

    def spied_expression(self, e, what, **kwargs):
        if what.startswith("constraint '"):
            seen['constraint'].add(what.split("'")[1])
        return expression(self, e, what, **kwargs)

    def spied_bounds(self, table, name, v):
        seen['variable'].add(name)
        return bounds(self, table, name, v)

    def spied_table(scope, dims, *args, **kwargs):
        seen['indexed'].add(tuple(dims))
        return table(scope, dims, *args, **kwargs)

    def spied_narrowed(scope, dims, where):
        seen['assumption'].update(dims)
        return narrowed(scope, dims, where)

    monkeypatch.setattr(queries_module.QueryBuilder, 'expression', spied_expression)
    monkeypatch.setattr(queries_module.QueryBuilder, 'bounds', spied_bounds)
    monkeypatch.setattr(conditions, 'table', spied_table)
    monkeypatch.setattr(attaching, 'narrowed', spied_narrowed)
    sps.build(EMPTY_ENTRIES_SPEC, EMPTY_ENTRIES_SOURCES).close()
    return seen


#: `limit` has a row at one of the four coordinates of `g` and `t`, so `capped` holds one row and has no `where`
#: to admit it early.
SPARSE_SPEC = named_spec(
    'over_g_t',
    {
        'parameters': {'limit': {'dims': ['g', 't'], 'missing': 'absent'}},
        'constraints': {'capped': {'dims': ['g', 't'], 'expression': 'x <= limit'}},
        'objective': {'sense': 'maximize'},
    },
)

SPARSE_SOURCES = {
    'g': ['a', 'b'],
    't': [0, 1],
    'limit': pl.DataFrame({'g': ['a'], 't': [0], 'value': [4.0]}),
}


#: `e` has no label, so `count(on, over=e)` is 0 at every `g`.
COUNTED_SPEC = named_spec(
    'over_g',
    {
        'dimensions': {'e': {}},
        'parameters': {'on': {'dims': ['g', 'e'], 'dtype': 'bool'}},
        'objective': {'sense': 'maximize'},
    },
)

COUNTED_SOURCES = {
    'g': ['a', 'b', 'c'],
    'e': [],
    'on': pl.DataFrame(schema={'g': pl.String, 'e': pl.String, 'value': pl.Boolean}),
}


def _indexed_wheres(monkeypatch: pytest.MonkeyPatch, spec: Spec) -> tuple[int, int, list]:
    """The model's columns and rows, and every `where` the build indexed over its entry's product."""
    table, indexed = conditions.table, []

    def spied_table(scope, dims, where, *args, **kwargs):
        if where is not None:
            indexed.append(where)
        return table(scope, dims, where, *args, **kwargs)

    monkeypatch.setattr(conditions, 'table', spied_table)
    with sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES) as model:
        metrics = model.metrics()
        return metrics.columns, metrics.rows, indexed


class TestContract:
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
        def test_a_where_that_admits_nothing_is_decided_without_its_product(self, monkeypatch, where, rows):
            """The flag's own table, or the empty dimension a curve counts along, says an entry holds no row."""
            spec = override(
                EMPTY_ENTRIES_TABLED_SPEC,
                [{'constraints': {'probe': {'dims': ['g', 't'], 'where': where, 'expression': 'x >= 0'}}}],
            )
            _, built, indexed = _indexed_wheres(monkeypatch, spec)
            assert built == rows, f'`{where}` admits {rows} of the 6 rows of `probe`'
            if not rows:
                assert not indexed, f'`{where}` admits no row, yet `probe` was indexed over its product'

        def test_a_variable_whose_where_one_parameter_empties_is_not_indexed(self, monkeypatch):
            spec = override(
                EMPTY_ENTRIES_TABLED_SPEC,
                [{'variables': {'gated': {'dims': ['g', 't'], 'where': 'flag', 'bounds': {'lower': 0}}}}],
            )
            columns, _, indexed = _indexed_wheres(monkeypatch, spec)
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
        def test_a_condition_that_holds_everywhere_is_dropped_from_its_where(
            self, monkeypatch, where, active, rows, read
        ):
            """PyPSA gates nearly every entry on `active`, which holds everywhere without investment periods."""
            spec = override(
                EMPTY_ENTRIES_TABLED_SPEC,
                [
                    EMPTY_ENTRIES_EVERYWHERE,
                    {'constraints': {'probe': {'dims': ['g', 't'], 'where': where, 'expression': 'x >= 0'}}},
                ],
            )
            sources = EMPTY_ENTRIES_EVERYWHERE_SOURCES | {
                'active': EMPTY_ENTRIES_EVERYWHERE_SOURCES['active'].with_columns(value=pl.Series(active))
            }
            table, indexed = conditions.table, []

            def spied_table(scope, dims, where, *args, **kwargs):
                if where is not None:
                    indexed.append(tuple(sorted(where.dims)))
                return table(scope, dims, where, *args, **kwargs)

            monkeypatch.setattr(conditions, 'table', spied_table)
            with sps.build(spec, sources) as model:
                assert model.metrics().rows == rows, f'`{where}` admits {rows} of the 6 rows of `probe`'
            assert indexed == read, f'`probe` was indexed over {indexed}, where what is left of `{where}` reads {read}'

    class TestAssumptions:
        @pytest.mark.parametrize(
            ('where', 'refused'),
            [
                pytest.param('flag', False, id='a-where-that-admits-nothing-is-not-read'),
                pytest.param('cap > 2', True, id='a-where-that-admits-a-unit-is-still-checked-there'),
            ],
        )
        def test_an_assumption_is_read_only_where_its_where_admits_a_coordinate(self, monkeypatch, where, refused):
            """`cap > 10` fails at every unit, so the data is refused exactly where the `where` admits one."""
            spec = override(
                EMPTY_ENTRIES_TABLED_SPEC, [{'assumptions': {'large': {'holds': 'cap > 10', 'where': where}}}]
            )
            real, read = attaching.narrowed, []

            def spied(scope, dims, where):
                read.append(tuple(dims))
                return real(scope, dims, where)

            monkeypatch.setattr(attaching, 'narrowed', spied)
            if refused:
                with pytest.raises(sps.errors.DataError, match='large'):
                    sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES)
                return
            sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES).close()
            assert not read, f'`{where}` admits no unit, yet `large` was read over {read}'


class TestEdgeCases:
    class TestAnEntryThatHoldsNoRow:
        """An entry that holds nothing is not queried, and the model is the one without it."""

        @pytest.mark.parametrize(
            ('kind', 'name'),
            [
                pytest.param('constraint', 'over_nothing', id='a-constraint-over-a-dimension-without-a-label'),
                pytest.param('constraint', 'admits_nothing', id='a-constraint-whose-where-admits-no-row'),
                pytest.param('variable', 'y', id='a-variable-over-a-dimension-without-a-label'),
                pytest.param(
                    'indexed', ('e',), id='an-entry-over-a-dimension-without-a-label-is-indexed-without-a-query'
                ),
                pytest.param('assumption', 'e', id='an-assumption-over-a-dimension-without-a-label'),
            ],
        )
        def test_an_entry_that_holds_no_row_is_not_queried(self, monkeypatch, kind, name):
            seen = _read(monkeypatch)
            assert name not in seen[kind], f'{name} holds no row, yet the build queried it'

        def test_an_entry_that_holds_a_row_is_still_queried(self, monkeypatch):
            seen = _read(monkeypatch)
            assert seen['constraint'] == {'live'}, 'only `live` holds a row, and it has to be queried'
            assert seen['variable'] == {'x'}, 'only `x` holds a column, and its bounds have to be queried'

        def test_a_constraint_without_a_where_is_indexed_only_inside_its_presences(self, monkeypatch):
            """A sparse absence narrows such a constraint, which indexed before its presences would hold its product."""
            table, unnarrowed = conditions.table, []

            def spied_table(scope, dims, where, index, start, presences=()):
                if index == InternalColumn.ROW and where is None and not presences:
                    unnarrowed.append(tuple(dims))
                return table(scope, dims, where, index, start, presences)

            monkeypatch.setattr(conditions, 'table', spied_table)
            with sps.build(SPARSE_SPEC, SPARSE_SOURCES) as model:
                assert model.metrics().rows == 1, '`limit` has one row, so `capped` keeps one'
            assert not unnarrowed, (
                f'`capped` was indexed over its full product {unnarrowed} before the presences that narrow it'
            )

        def test_a_constraint_with_a_where_and_presences_reads_its_where_once(self, monkeypatch):
            """The `where` indexes the rows, and the presences only narrow them: reading it again to narrow them cost the whole read twice."""
            spec = override(
                SPARSE_SPEC,
                [{'parameters': {'on': {'dims': ['g'], 'dtype': 'bool'}}, 'constraints': {'capped': {'where': 'on'}}}],
            )
            sources = SPARSE_SOURCES | {'on': pl.DataFrame({'g': ['a', 'b'], 'value': [True, False]})}
            narrowed, read = conditions.narrowed, []

            def spied_narrowed(scope, dims, where):
                if where is not None:
                    read.append(tuple(dims))
                return narrowed(scope, dims, where)

            monkeypatch.setattr(conditions, 'narrowed', spied_narrowed)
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
        def test_a_count_over_a_dimension_without_a_label_is_zero_without_a_query(self, monkeypatch, where, columns):
            """`breakpoint` is empty for most of PyPSA's components, and each curve's assumptions count along it."""
            counted = []
            real = conditions._ConditionQuery._join_reduction

            def spied(self, label, build, on):
                if label == 'count':
                    counted.append(on)
                return real(self, label, build, on)

            monkeypatch.setattr(conditions._ConditionQuery, '_join_reduction', spied)
            spec = override(COUNTED_SPEC, [{'variables': {'x': {'where': where}}}])
            with sps.build(spec, COUNTED_SOURCES) as model:
                assert model.metrics().columns == columns, (
                    f'a count over nothing is 0, so `{where}` holds at {columns} of 3'
                )
            assert not counted, f'counted over {counted}, a dimension without a label, with a query'

        def test_entries_that_hold_no_row_over_the_same_dimensions_share_one_empty_table(self, monkeypatch):
            """PyPSA's spec has hundreds of entries without a row, and an empty table for each was a fixed cost each."""
            tables, real = {}, Assembly._empty_table

            def counted(self, dims, index):
                table = real(self, dims, index)
                tables[id(table)] = (tuple(sorted(dims)), index)
                return table

            monkeypatch.setattr(Assembly, '_empty_table', counted)
            spec = override(
                EMPTY_ENTRIES_TABLED_SPEC,
                [
                    {'variables': {'y': {'dims': ['g', 'e'], 'bounds': {'lower': 0}}}},
                    {
                        'constraints': {
                            f'unlabelled_{i}': {'dims': ['g', 'e'], 'expression': 'y >= 0'} for i in range(3)
                        }
                    },
                ],
            )
            sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES).close()
            built = sorted(tables.values())
            assert built == [(('e', 'g'), InternalColumn.COL), (('e', 'g'), InternalColumn.ROW)], (
                f'empty tables were built for {built}, where one per dimensions and index column is enough'
            )

        def test_a_parameter_table_with_no_row_is_not_checked_for_its_coordinates(self, monkeypatch):
            """`flag` and `on` arrive with no row, so they have no coordinate to refuse, and `cap` over `g` has rows."""
            checked = []
            real = _encoding._coordinate_positions

            def counted(dims, *args):
                checked.append(dims)
                return real(dims, *args)

            monkeypatch.setattr(_encoding, '_coordinate_positions', counted)
            sps.build(EMPTY_ENTRIES_TABLED_SPEC, EMPTY_ENTRIES_TABLED_SOURCES).close()
            assert checked == [('g',)], (
                f'the coordinates of tables over {checked} were checked, where only cap has a row'
            )

    class TestAWhereTheDataSettles:
        """A condition that admits nothing, or everything, is decided without building what it would filter."""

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
            plans, real = [], conditions.collected_all

            def planned(queries):
                queries = list(queries)
                plans.extend(query.explain(optimized=False).count('JOIN:') for query in queries)
                return real(queries)

            monkeypatch.setattr(conditions, 'collected_all', planned)
            spec = override(
                EMPTY_ENTRIES_TABLED_SPEC,
                [
                    EMPTY_ENTRIES_EVERYWHERE,
                    {'parameters': {'filled': {'dims': ['g', 't'], 'missing': 3.0}}},
                    {'constraints': {'probe': {'dims': ['g', 't'], 'where': where, 'expression': 'x >= 0'}}},
                ],
            )
            sps.build(
                spec, EMPTY_ENTRIES_EVERYWHERE_SOURCES | {'filled': EMPTY_ENTRIES_EVERYWHERE_SOURCES['level']}
            ).close()
            assert plans == [joins], f'counting `{where}` took {plans} joins, where it needs {joins}'

    class TestAssumptions:
        def test_a_build_with_assumptions_reports_the_time_its_attach_took(self):
            """The assumptions attach the sources before the engine runs, and that attach is the one the build times."""
            spec = override(EMPTY_ENTRIES_TABLED_SPEC, [{'assumptions': {'capped': {'holds': 'cap > 0'}}}])
            with sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES) as model:
                attach = model.metrics().attach_seconds
            assert attach > 0, 'the one attach of a build with assumptions is timed, whoever asked for it'

        def test_a_build_with_assumptions_attaches_its_sources_once(self, monkeypatch):
            """The assumptions are checked on the attach a build reads, rather than on one of their own."""
            from specsolve import _api

            calls = []
            real = _api.attach

            def counted(*args):
                calls.append(1)
                return real(*args)

            monkeypatch.setattr(_api, 'attach', counted)
            spec = override(EMPTY_ENTRIES_TABLED_SPEC, [{'assumptions': {'capped': {'holds': 'cap > 0'}}}])
            sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES).close()
            assert len(calls) == 1, f'the sources were attached {len(calls)} times in one build'

        def test_an_atom_the_assumptions_and_the_build_share_is_read_once(self, monkeypatch):
            """The assumptions and the entries specialize their `where` to one read of each atom, made at attach."""
            reads, real = [], conditions.collected_all

            def counted(queries):
                queries = list(queries)
                reads.extend(queries)
                return real(queries)

            monkeypatch.setattr(conditions, 'collected_all', counted)
            spec = override(
                EMPTY_ENTRIES_TABLED_SPEC,
                [
                    {
                        'constraints': {'probe': {'dims': ['g', 't'], 'where': 'cap > 2', 'expression': 'x >= 0'}},
                        'assumptions': {'positive': {'holds': 'cap > 0', 'where': 'cap > 2'}},
                    }
                ],
            )
            sps.build(spec, EMPTY_ENTRIES_TABLED_SOURCES).close()
            assert len(reads) == 1, f'`cap > 2` was read {len(reads)} times for one build'
