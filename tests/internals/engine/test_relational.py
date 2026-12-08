"""The relational lane as such: matrix assembly, solver indices and the solver handoff, read off what a build holds.

What attaching refuses and takes, and where the lanes differ by design, are in ``frozen/relational.yaml``.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from mathspec.program import Mask, ParameterDefined
from mathspec.spec import Spec

import specsolve as sps
from specsolve._attached import AttachedSources, Dimension, Positions
from specsolve._engine import coverage, indices, positional, queries, readback
from specsolve._engine.assembly import Assembly, _collapsed_share, _share_facts, _sorted_query
from specsolve._engine.queries import QueryBuilder
from specsolve._engine.scope import Scope
from specsolve._engine.terms import Term
from specsolve._names import COEFF, COL, COL_L, COL_R, ROW
from specsolve._sinks import SOLVERS, WRITERS
from specsolve._sinks.highs import Highs
from specsolve._sinks.tables import ranges
from specsolve._sources import tidy_sources
from specsolve.errors import DataError, LanguageError, SpecsolveError
from tests.conftest import (
    SOLVER_VECTOR_LOAD,
    SOLVER_VECTOR_SPEC,
    build_program,
    override,
    primal_by_coordinate,
    solve_built,
    solve_written_file,
)
from tests.differential import RTOL, differential
from tests.fixtures import raw_of
from tests.models import RELATIONAL_NODE_CAP_SPEC, relational_dispatch_program, relational_dispatch_sources
from tests.oracle import linopy, pd, transport_linopy_objective, xr

# --- two whole models ---

TRANSPORT = raw_of("""
dimensions: {snapshot: {dtype: int, ordered: true}, bus: {}, generator: {}, line: {}}
relations: {gen_bus: {key: generator, values: bus}, from: {key: line, values: bus}, to: {key: line, values: bus}}
parameters: {p_max: {dims: [generator]}, cost: {dims: [generator]}, cap: {dims: [line]}, cap_low: {dims: [line]}, load: {dims: [snapshot, bus]}}
variables:
  p: {dims: [snapshot, generator], bounds: {lower: 0, upper: p_max}}
  f: {dims: [snapshot, line], bounds: {lower: cap_low, upper: cap}}
constraints:
  balance:
    dims: [snapshot, bus]
    expression: sum(p, over=generator, by=gen_bus[bus]) + sum(f, over=line, by=to[bus]) - sum(f, over=line, by=from[bus]) == load
objective: {sense: minimize, expression: sum(p * cost)}
""")


def _dispatch_linopy_objective(gens: pd.DataFrame, load: pd.DataFrame) -> float:
    gi, li = gens.set_index('generator'), load.set_index('snapshot')['value']
    p_max, cost, load_da = (xr.DataArray.from_series(s) for s in (gi['p_max'], gi['cost'], li))
    m = linopy.Model()
    mask = (p_max > 0).broadcast_like(load_da * p_max)
    p = m.add_variables(lower=0, upper=p_max, coords=[li.index, gi.index], name='p', mask=mask)
    m.add_constraints(p.sum('generator') == load_da, name='power_balance')
    m.add_objective((p * cost).sum())
    m.solve(solver_name='highs', output_flag=False)
    return float(m.objective.value)


def _round_trip(built, oracle: float, lp) -> object:
    """*built* solved into ``highs`` and through an LP file HiGHS re-reads, both at the linopy oracle's objective."""
    result = solve_built(built)
    assert result.is_ok
    assert result.objective == pytest.approx(oracle, rel=RTOL), 'the direct handoff reaches the oracle'
    WRITERS['.lp'].write(built.tables, lp)
    assert solve_written_file(lp) == pytest.approx(oracle, rel=RTOL), 'the LP file reaches the oracle'
    return result


class TestTwoModelsRoundTrip:
    def test_dispatch_and_transport_reach_the_linopy_oracle(self, relational_dispatch_data, transport_data, tmp_path):
        """Below `specsolve.build` and through it, down to the dispatch and the flows."""
        gens, load = relational_dispatch_data
        built = build_program(relational_dispatch_program(), relational_dispatch_sources(gens, load))
        primal = _round_trip(built, _dispatch_linopy_objective(gens, load), tmp_path / 'dispatch.lp').to_pandas('p')
        assert len(primal) == int((gens['p_max'] > 0).sum()) * len(load), 'a row the condition leaves out is absent'
        assert set(primal.columns) == {'snapshot', 'generator', 'value'}, 'primal joins back to the coordinates'
        balance = primal.groupby('snapshot')['value'].sum().sort_index()
        assert np.allclose(balance, load.set_index('snapshot')['value'].sort_index()), 'dispatch meets every load'

        gens, lines, load = transport_data
        oracle = transport_linopy_objective(gens, lines, load)
        assert np.isfinite(oracle), 'oracle model must be feasible'
        g, ln = gens.set_index('generator'), lines.set_index('line')
        sources = {'p_max': g['p_max'], 'cost': g['cost'], 'cap': ln['cap'], 'cap_low': -ln['cap'], 'load': load}
        sources |= {'snapshot': load['snapshot'].unique(), 'bus': load['bus'].unique()}
        sources |= {'generator': gens[['generator']], 'line': lines[['line']], 'gen_bus': gens[['generator', 'bus']]}
        sources |= {end: ln[f'{end}_bus'].rename('bus').reset_index() for end in ('from', 'to')}
        with sps.build(TRANSPORT, sources) as model:
            flows = _round_trip(model._built, oracle, tmp_path / 'transport.lp').to_pandas('f')
        assert (flows['value'].abs() <= flows['line'].map(ln['cap']) + 1e-6).all()


# --- what bind takes ---

#: A dimension, a relation and a parameter, so each kind of source can come short of a column.
MAPPED = raw_of("""
dimensions: {g: {dtype: str}, b: {dtype: str}}
relations: {gen_bus: {key: g, values: b}}
parameters: {p_max: {dims: [g]}}
variables: {x: {dims: [g], bounds: {lower: 0, upper: p_max}}}
constraints: {k: {dims: [b], expression: 'sum(x, over=g, by=gen_bus[b]) <= 10'}}
objective: {sense: maximize, expression: sum(x)}
""")
#: Asymmetric, so a transposition changes the answer rather than hiding in it.
CAPS = {('n1', 'n1'): 1.0, ('n2', 'n1'): 5.0, ('n1', 'n2'): 500.0, ('n2', 'n2'): 1.0}


class TestWhatBindRefusesAndWhatItTakes:
    """Settled at attach, before a solver is opened, where the only inputs are the model and the shape of the data."""

    @pytest.mark.parametrize(('name', 'short', 'match'), [
        pytest.param('p_max', None, "no data provided for parameter 'p_max'", id='a-parameter-not-given'),
        pytest.param('g', {'gg': ['w', 's']}, "without a 'g' column", id='a-labels-table'),
        pytest.param('gen_bus', {'g': ['w'], 'bus': ['n']}, r"declares, \['g', 'b'\]", id='a-relation'),
        pytest.param('p_max', {'gg': ['w'], 'value': [5.0]}, 'is missing columns', id='a-parameter'),
    ])  # fmt: skip
    def test_a_parquet_path_short_of_a_column_or_a_source_is_refused_by_name(self, tmp_path, name, short, match):
        """All parquet paths are read in one pass, and a file short of a column is left to the reader that names it."""
        given = {'g': {'g': ['w', 's']}, 'b': {'b': ['n', 'e']}, 'gen_bus': {'g': ['w', 's'], 'b': ['n', 'e']}}
        given |= {'p_max': {'g': ['w', 's'], 'value': [5.0, 5.0]}, name: short}
        paths = {key: str(tmp_path / f'{key}.parquet') for key, table in given.items() if table is not None}
        for key, path in paths.items():
            pl.DataFrame(given[key]).write_parquet(path)
        with pytest.raises(DataError, match=match):
            tidy_sources(Spec(**MAPPED).program, paths)

    def test_a_named_column_attaches_by_name_not_position(self):
        """Two dimensions over one label space let a transposed source type-check, so attaching by name shows it."""
        spec = raw_of("""
        dimensions: {from_bus: {dtype: str}, to_bus: {dtype: str}}
        parameters: {cap: {dims: [from_bus, to_bus]}}
        variables: {f: {dims: [from_bus, to_bus], bounds: {lower: 0, upper: cap}}}
        objective: {sense: maximize, expression: sum(f)}
        """)

        def tidied(names: list[str]) -> dict:
            wide = pd.DataFrame([(a, b, v) for (a, b), v in CAPS.items()], columns=[*names, 'value'])
            given = {'cap': wide, 'from_bus': ['n1', 'n2'], 'to_bus': ['n1', 'n2']}
            columns = tidy_sources(Spec(**spec).program, given)['cap'].to_dict(as_series=False)
            return dict(zip(zip(columns['from_bus'], columns['to_bus'], strict=True), columns['value'], strict=True))

        assert tidied(['from_bus', 'to_bus']) == CAPS
        assert tidied(['to_bus', 'from_bus']) == {(f, t): v for (t, f), v in CAPS.items()}

    @pytest.mark.parametrize(('dtype', 'stray'), [
        pytest.param(pl.Categorical, 'c', id='categorical'),
        pytest.param(pl.Enum(['b', 'a']), None, id='enum-in-another-order'),
        pytest.param(pl.Enum(['z', 'a', 'b']), 'z', id='enum-with-a-label-the-dimension-lacks'),
        pytest.param(pl.Enum(['c', 'b', 'a']), 'c', id='enum-in-another-order-with-a-stray-label'),
    ])  # fmt: skip
    def test_a_dictionary_encoded_source_column_binds_like_a_plain_one(self, dtype, stray):
        """A dictionary of its own is a source encoding, re-encoded at attach, and a stray label is refused whatever it is."""
        cap = pl.DataFrame({'node': ['a', 'b'], 'value': [3.0, 4.0]}).with_columns(pl.col('node').cast(dtype))
        with sps.solve(RELATIONAL_NODE_CAP_SPEC, {'node': ['a', 'b'], 'cap': cap}) as from_encoded:
            assert from_encoded.objective == pytest.approx(7.0), 'the encoding changed the model'
        if stray:
            cap = pl.DataFrame({'node': ['a', stray], 'value': [3.0, 4.0]}).with_columns(pl.col('node').cast(dtype))
            with pytest.raises(DataError, match=f"not labels of it: '{stray}'"):
                sps.build(RELATIONAL_NODE_CAP_SPEC, {'node': ['a', 'b'], 'cap': cap})

    def test_an_awkward_path_is_a_value_not_syntax(self, tmp_path):
        """A quote in a directory name is as dull as one in a label, to a parquet source, the LP writer and archive."""
        odd = tmp_path / "o'brien"
        odd.mkdir()
        pl.DataFrame({'t': [0, 1], 'value': [1.0, 2.0]}).write_parquet(odd / 'load.parquet')
        pl.DataFrame({'t': [0, 1]}).write_parquet(odd / 'labels.parquet')
        spec = override(SOLVER_VECTOR_SPEC, **{'objective.expression': 'sum(x, over=t)'})
        sources = {'load': str(odd / 'load.parquet'), 't': str(odd / 'labels.parquet')}
        sps.write(spec, sources, odd / 'model.lp')
        assert sps.solve(spec, sources, archive=odd / 'solution').objective == pytest.approx(3.0), 'p meets each load'
        assert (odd / 'solution' / 'answer' / 'primal' / 'x.parquet').exists()


# --- the constant of a constraint ---

#: `x` minimized over `i` and `y` beside it, with a parameter in the constant.
CONSTANT_SPEC = raw_of("""
dimensions: {i: {dtype: int}}
parameters: {floor: {dims: [i]}}
variables: {x: {dims: [i], bounds: {lower: 0}}, y: {dims: [i], bounds: {lower: 0}}}
constraints: {c: {dims: [i], expression: x >= floor}}
objective: {sense: minimize, expression: sum(x) + sum(y)}
""")


class TestTheConstantOfAConstraint:
    def test_a_constant_term_with_no_value_at_a_row_it_is_owed_is_refused(self, monkeypatch):
        """With the zero of an empty sum left unwritten, `south` has a row and no cap, refused rather than read as zero."""
        spec = raw_of("""
        dimensions: {generator: {}, bus: {dtype: str}}
        relations: {gen_bus: {key: generator, values: bus}}
        parameters: {capacity: {dims: [generator]}}
        variables: {imports: {dims: [bus], bounds: {lower: 0, upper: 100}}}
        constraints: {import_limit: {dims: [bus], expression: 'imports <= sum(capacity, over=generator, by=gen_bus[bus])'}}
        objective: {sense: maximize, expression: 'sum(imports, over=bus)'}
        """)
        sources = {'bus': ['north', 'south'], 'capacity': pd.Series({'g1': 3.0, 'g2': 4.0}, name='value')}
        sources |= {
            'generator': ['g1', 'g2'],
            'gen_bus': pl.DataFrame({'generator': ['g1', 'g2'], 'bus': ['north'] * 2}),
        }
        with sps.build(spec, sources) as model:
            assert model.metrics().rows == 2, 'the empty sum is a zero, so `south` keeps its row'
        monkeypatch.setattr(QueryBuilder, '_empty_sums', lambda self, p: p)
        with pytest.raises(DataError, match="'import_limit': parameter 'capacity' covers 1 fewer coordinates"):
            sps.build(spec, sources)

    def test_a_constant_read_again_out_of_order_is_spliced_in_row_order(self, monkeypatch):
        """An update splices a constraint's rows over the ones it owns with no sort of its own."""
        constant_query = coverage.constant_query

        def backwards(*args):
            query, gaps = constant_query(*args)
            return query.sort(ROW, descending=True), gaps

        with sps.build(CONSTANT_SPEC, {'i': [0, 1, 2], 'floor': [1.0, 2.0, 3.0]}) as model:
            monkeypatch.setattr(coverage, 'constant_query', backwards)
            model.update({'floor': [5.0, 6.0, 7.0]})
            rows = model._built.tables.rows
        assert rows.select(ROW, 'constant').rows() == [(0, 5.0), (1, 6.0), (2, 7.0)], 'each row beside its new value'


# --- the index space ---

SIZES = {'a': 3, 'b': 4, 'c': 5}


def _abc(where=None, reads=(), level=None, constraint=None, y=False) -> tuple[dict, dict]:
    """`x` over ``(c, a, b)`` under *where*, which reads `level` over *reads*, ``level(k)`` at a coordinate *k*.

    `open` and `cap` over `b`, and `share` over `a`, are there for a constraint `c` to read.
    """
    spec = raw_of("""
    dimensions: {a: {dtype: int}, b: {dtype: int}, c: {dtype: int}}
    parameters: {open: {dims: [b], dtype: bool, missing: false}, cap: {dims: [b]}, share: {dims: [a]}}
    variables: {x: {dims: [c, a, b], bounds: {lower: 0}}}
    objective: {sense: minimize, expression: sum(x)}
    """)
    spec['constraints'] = {'c': constraint} if constraint else {}
    if where:
        spec['variables']['x']['where'] = where
    if y:
        spec['variables']['y'] = {'dims': ['a', 'b', 'c'], 'bounds': {'lower': 0}}
        spec['objective']['expression'] = 'sum(x) + sum(y)'
    sources = {d: list(range(n)) for d, n in SIZES.items()}
    sources |= {'open': [True, False, True, True], 'cap': [1.0, 2.0, 3.0, 4.0], 'share': [1.0, 2.0, 3.0]}
    if reads:
        rows = [dict(zip(reads, k, strict=True)) | {'value': level(k)} for k in np.ndindex(*(SIZES[d] for d in reads))]
        flag = isinstance(rows[0]['value'], bool)
        spec['parameters']['level'] = {'dims': list(reads)} | ({'dtype': 'bool', 'missing': False} if flag else {})
        sources['level'] = pl.DataFrame(rows)
    return spec, sources


def _odd(k: tuple[int, ...]) -> float:
    """1 or 2 by the parity of the coordinate's sum, so ``level > 1`` keeps half the coordinates."""
    return 1.0 + sum(k) % 2


def _coupled(where: str | None) -> dict:
    return {'dims': ['c', 'a', 'b'], 'expression': 'x + 2 * y + x * y <= 1'} | ({'where': where} if where else {})


class TestTheIndexSpace:
    """Which rows exist, and in what order, is decided by the entry and never by the data."""

    def test_a_condition_several_entries_share_is_read_once(self, spy):
        """A variable, a constraint and a region under one condition each read it off the data, three reads for one answer."""
        spec = raw_of("""
        dimensions: {g: {}, t: {dtype: int, ordered: true}}
        parameters: {live: {dims: [g], dtype: bool}, cap: {dims: [g]}}
        variables:
          x: {dims: [g, t], where: live, bounds: {lower: 0, upper: cap}}
          y: {dims: [g, t], bounds: {lower: 0, upper: 1}}
        expressions: {used: {dims: [g, t], cases: {running: {when: live, expression: x}}, otherwise: y}}
        constraints:
          limit: {dims: [g, t], where: live, expression: x <= cap}
          floor: {dims: [g, t], expression: used >= 1}
        objective: {sense: minimize, expression: sum(x) + sum(y)}
        """)
        sources = {'g': ['a', 'b', 'c'], 't': [0, 1], 'live': [True, False, True], 'cap': [1.0, 2.0, 3.0]}
        on = Mask(ParameterDefined('live', ('g',)))
        read = [spy(m, 'narrowed', lambda s, dims, where: dims if where == on else None) for m in (indices, queries)]
        with sps.build(spec, sources) as model:
            metrics = model.metrics()
            assert (metrics.columns, metrics.rows) == (10, 10), '`live` holds at two of three `g`, each over two `t`'
        assert [tuple(dims) for calls in read for dims in calls] == [('g',)], 'read once, over the dimension it reads'

    @pytest.mark.parametrize('reads', [
        pytest.param(('a',), id='the-first'),
        pytest.param(('b',), id='the-middle'),
        pytest.param(('c',), id='the-last'),
        pytest.param(('a', 'b'), id='the-first-two'),
        pytest.param(('a', 'c'), id='the-outer-two'),
        pytest.param(('b', 'c'), id='the-last-two'),
    ])  # fmt: skip
    def test_a_condition_on_any_of_the_dimensions_indexes_the_survivors_row_major_without_a_sort(self, spy, reads):
        """Column indices are contiguous over what the condition leaves, row-major over the dimensions in name order."""
        spec, sources = _abc('level', reads, lambda k: sum(k) % 3 != 0)
        live = {k: sum(k) % 3 != 0 for k in np.ndindex(*(SIZES[d] for d in reads))}
        expected = [k for k in np.ndindex(*SIZES.values()) if live[tuple(k[list(SIZES).index(d)] for d in reads)]]
        whole = set(SIZES)
        emitted = spy(
            indices, 'in_position_order', lambda t, at: t[at].is_sorted() if whole <= set(t.columns) else None
        )
        with sps.build(spec, sources) as model:
            indexed = model._built.variables['x'].table.collect()
        assert sps.check(spec).variables['x'].dims == ('a', 'b', 'c'), 'the dimensions sort by name'
        assert indexed[COL].to_list() == list(range(len(expected))), 'column indices must be contiguous and ascending'
        assert list(indexed.select('a', 'b', 'c').iter_rows()) == expected, 'row-major over a, b, c, the survivors only'
        assert emitted == [True], 'the rows left out of index order, so this layout pays for a sort the others do not'

    @pytest.mark.parametrize(('where', 'reads', 'keys', 'kept'), [
        pytest.param(None, (), None, None, id='no-condition'),
        pytest.param('level > 1 OR level <= 1', ('b',), None, None, id='a-condition-that-keeps-every-coordinate'),
        pytest.param('level > 1', ('b',), ('b',), 2, id='a-condition-on-one-dimension'),
        pytest.param('level > 1', ('a', 'c'), ('a', 'c'), 7, id='a-condition-on-two-apart'),
        pytest.param('level > 1', ('a', 'b', 'c'), ('a', 'b', 'c'), 30, id='a-condition-on-every-dimension'),
    ])  # fmt: skip
    def test_an_entry_is_present_at_what_its_condition_keeps_of_the_dimensions_it_reads(self, where, reads, keys, kept):
        """An index table holds its condition's survivors once per coordinate of the rest, so its presence is those alone."""
        with sps.build(*_abc(where, reads, _odd, _coupled(where), y=True)) as model:
            for held in (model._built.variables['x'], model._built.constraints['c']):
                if keys is None:
                    assert held.present is None, 'built at every coordinate, so nothing is left to say'
                    continue
                assert held.present.keys == keys, 'keyed by the dimensions the condition reads, in name order'
                survivors = held.present.table.collect()
                assert survivors.height == kept, 'one row for each coordinate the condition keeps'
                in_order = held.table.select(keys).unique(maintain_order=True).collect()
                assert survivors.equals(in_order), 'the survivors, in the order the index table holds them'
            indexed = model._built.variables['x'].table.collect()
        if keys is None:
            with sps.build(*_abc(constraint=_coupled(None), y=True)) as model:
                bare = model._built.variables['x'].table.collect()
            assert indexed.equals(bare), 'a condition that removes nothing shifts no solver index'

    @pytest.mark.parametrize(('where', 'read', 'rows', 'keys'), [
        pytest.param(None, {'b'}, 30, ('a', 'b', 'c'), id='no-condition-of-its-own-is-present-at-its-own-rows'),
        pytest.param('level > 1', {'b'}, 30, ('b',), id='the-condition-its-variable-has'),
        pytest.param('share > 1', {'a', 'b'}, 20, ('a', 'b', 'c'), id='a-condition-on-another-dimension'),
    ])  # fmt: skip
    def test_a_constraint_its_terms_narrow_is_indexed_over_what_they_and_its_condition_read(
        self, spy, monkeypatch, where, read, rows, keys
    ):
        """A row whose terms are all absent is not built, and an absent `x` reads only `b`, so the full product is never narrowed."""
        constraint = {'dims': ['a', 'b', 'c'], 'expression': 'x <= 1'} | ({'where': where} if where else {})
        spec, sources = _abc('level > 1', ('b',), _odd, constraint)
        narrowed = spy(indices, 'where_present', lambda t, presences: set(SIZES) & set(t.collect_schema().names()))

        def index_table() -> tuple:
            with sps.build(spec, sources) as model:
                held = model._built.constraints['c']
                return held.table.collect(), held.present.keys, held.present.table.collect()

        built, present, table = index_table()
        assert narrowed == [read], 'the presence narrowed the dimensions it and the condition read, not the product'
        assert built.height == rows, 'the survivors over the dimensions read, at each coordinate of the rest'
        assert present == keys, 'keyed by what the rows were narrowed over'
        if keys == ('a', 'b', 'c'):
            assert table.equals(built.select('a', 'b', 'c')), 'a presence no condition says is the rows themselves'
        monkeypatch.setattr(indices, '_condition_dims', lambda dims, condition, presences=(): dims)
        assert built.equals(index_table()[0]), 'the index table narrowing the full product gives'

    @pytest.mark.parametrize(('dtype', 'labels', 'others', 'held'), [
        pytest.param('str', ['c', 'a', 'b'], ['a', 'd'], pl.Enum(['c', 'a', 'b']), id='a-string-is-an-enum-inside'),
        pytest.param('int', [2, 0, 1], [0, 5], pl.Int64, id='integers-rotated'),
        pytest.param('int', [3, 2, 1], [0, 5], pl.Int64, id='integers-descending'),
    ])  # fmt: skip
    def test_a_label_keeps_its_row_and_its_type_and_reads_back_in_label_order(self, dtype, labels, others, held):
        """A string is an ``Enum`` for the build and ``String`` handed back, which a sweep's slices concatenate."""
        spec = override(RELATIONAL_NODE_CAP_SPEC, **{'dimensions.node.dtype': dtype})
        caps = {label: 10.0 * i + 1.0 for i, label in enumerate(labels)}
        cap = pl.DataFrame({'node': list(caps), 'value': list(caps.values())})
        with sps.build(spec, {'node': labels, 'cap': cap}) as model:
            assert model._built.variables['x'].table.collect_schema()['node'] == held
            result = model.solve()
            primal, x = result.primal('x'), primal_by_coordinate(result, 'x', 'node')
        assert primal.schema['node'] == cap.schema['node'], 'what leaves is what a caller can join against'
        assert list(x) == labels, 'read-back follows label order, not source order'
        assert x == pytest.approx(caps), 'each x on its own label, bound by its own cap'
        assert primal.join(cap, on='node').height == 3, "the caller's own table joins"
        other = pl.DataFrame({'node': others, 'value': [1.0, 2.0]})
        with sps.build(spec, {'node': pl.DataFrame({'node': others}), 'cap': other}) as model:
            assert pl.concat([primal, model.solve().primal('x')]).height == 5, 'solutions over other labels concatenate'

    def test_every_entry_owns_a_contiguous_run_and_a_missing_value_can_satisfy_a_condition(self):
        """An entry's share of a solver vector is a slice; under `not` or `or` a missing value can make a condition true."""
        spec = raw_of("""
        dimensions: {i: {dtype: int}, j: {dtype: str}}
        parameters: {cap: {dims: [i]}, a: {dims: [i], missing: absent}, b: {dims: [i], missing: absent}}
        variables:
          x: {dims: [i], bounds: {lower: 0, upper: cap}}
          y: {dims: [i, j], bounds: {lower: 0}}
          z: {dims: [j], bounds: {lower: 0}}
          absent: {dims: [i], where: not a, bounds: {lower: 0, upper: 1}}
          either: {dims: [i], where: a > 0 or b > 0, bounds: {lower: 0, upper: 1}}
          both: {dims: [i], where: a and a > 0, bounds: {lower: 0, upper: 1}}
          mixed: {dims: [i], where: a and not b, bounds: {lower: 0, upper: 1}}
        constraints: {c1: {dims: [i], expression: x >= cap}, c2: {dims: [i, j], expression: y >= 0}}
        objective: {sense: minimize, expression: 'sum(x, over=i)'}
        """)
        sources = {'i': [0, 1, 2, 3], 'j': ['a', 'b'], 'cap': [1.0, 2.0, 3.0, 4.0]}
        sources |= {'a': pd.Series({0: 5.0, 1: -1.0}, name='value'), 'b': pd.Series({2: 7.0}, name='value')}
        with sps.build(spec, sources) as model:
            built = model._built
            surviving = {
                name: sorted(built.variables[name].table.select('i').collect().to_series())
                for name in ('absent', 'either', 'both', 'mixed')
            }
            runs = (built.variables, built.tables.column_count, COL), (built.constraints, built.tables.row_count, ROW)
            for held, total, index in runs:
                at = 0
                for name, entry in held.items():
                    assert entry.start == at, f'{name} does not start where the previous entry ended'
                    numbered = entry.table.select(index).collect().to_series()
                    assert sorted(numbered) == list(range(at, at + entry.height)), f'{name} is not a contiguous run'
                    at += entry.height
                assert at == total, 'the runs do not tile the index'
        assert surviving == {'absent': [2, 3], 'either': [0, 2], 'both': [0], 'mixed': [0, 1]}, (
            '`a` missing is the whole of `not a`, i=2 qualifies on `b`, and `a` is certain where `b` is not'
        )

    @pytest.mark.parametrize(('declared', 'dtype', 'grown'), [
        pytest.param({'dtype': 'int'}, pl.Int64, [0, 1], id='a-declared-dtype'),
        pytest.param({}, pl.String, ['a', 'b'], id='the-default-dtype-str'),
    ])  # fmt: skip
    def test_a_dimension_with_no_labels_keeps_its_declared_dtype(self, declared, dtype, grown):
        """polars infers `Null` from no labels and a `Null` key joins nothing, so an empty dimension keeps its dtype."""
        spec = raw_of("""
        parameters: {c: {dims: [cut]}}
        variables: {x: {dims: [cut], bounds: {lower: 0}}}
        objective: {sense: minimize, expression: sum(x * c)}
        """) | {'dimensions': {'cut': declared}}
        with sps.build(spec, {'c': pl.DataFrame(schema={'cut': dtype, 'value': pl.Float64}), 'cut': []}) as model:
            assert model._built.tables.column_count == 0
        with sps.build(spec, {'c': pl.DataFrame({'cut': grown, 'value': [1.0, 2.0]}), 'cut': grown}) as model:
            assert model._built.tables.column_count == 2


# --- what reaches the solver as a coefficient ---

#: g1 and g2 share a bus, so grouping merges one variable twice, which a broadcast `over` creates.
BROADCAST_GROUP_SUM = raw_of("""
dimensions: {snapshot: {dtype: int, ordered: true}, generator: {dtype: str}, bus: {dtype: str}}
relations: {gen_bus: {key: generator, values: bus}}
parameters: {w: {dims: [generator]}, limit: {dims: [snapshot, bus]}}
variables: {x: {dims: [snapshot], bounds: {lower: 0, upper: 10}}}
constraints: {cap: {dims: [snapshot, bus], expression: 'sum(x * w, over=generator, by=gen_bus[bus]) <= limit'}}
objective: {sense: maximize, expression: sum(x)}
""")
BROADCAST_SOURCES = {
    'snapshot': [0, 1],
    'generator': ['g1', 'g2', 'g3'],
    'bus': ['b1', 'b2'],
    'w': [1.0, 2.0, 5.0],
    'limit': pl.DataFrame({'snapshot': [0, 0, 1, 1], 'bus': ['b1', 'b2'] * 2, 'value': [9.0, 100.0] * 2}),
    'gen_bus': pl.DataFrame({'generator': ['g1', 'g2', 'g3'], 'bus': ['b1', 'b1', 'b2']}),
}
#: `y * w` holds a row per (bus, snapshot) and a column per bus; `w` is unequal, so a last write is not the sum.
BROADCAST_OBJECTIVE = raw_of("""
dimensions: {snapshot: {dtype: int, ordered: true}, bus: {dtype: str}}
parameters: {w: {dims: [snapshot]}, floor: {dims: [bus]}}
variables: {y: {dims: [bus], bounds: {lower: 0, upper: 100}}}
constraints: {atleast: {dims: [bus], expression: y >= floor}}
objective: {sense: minimize, expression: sum(y * w)}
""")
BROADCAST_OBJECTIVE_SOURCES = {
    'snapshot': [0, 1, 2, 3],
    'bus': ['b0', 'b1', 'b2'],
    'w': [1.0, 10.0, 100.0, 1000.0],
    'floor': [1.0, 2.0, 3.0],
}
#: `q` over snapshot alone, priced per generator, so `sum(q * price)` puts a row per generator on one column.
REDUCED_PRICE = raw_of("""
dimensions: {snapshot: {dtype: int, ordered: true}, generator: {dtype: str}}
parameters: {price: {dims: [snapshot, generator]}, load: {dims: [snapshot]}}
variables: {q: {dims: [snapshot], bounds: {lower: 0, upper: 10}}}
constraints: {floor: {dims: [snapshot], expression: q >= load}}
objective: {sense: minimize, expression: sum(q * price)}
""")
REDUCED_PRICE_SOURCES = {
    'snapshot': [0, 1],
    'generator': ['g0', 'g1', 'g2'],
    'price': pl.DataFrame(
        {'snapshot': [0] * 3 + [1] * 3, 'generator': ['g0', 'g1', 'g2'] * 2, 'value': [1.0, 2.0, 3.0] * 2}
    ),
    'load': [5.0, 5.0],
}
#: `p >= lb` at a cost, for the objectives that name `p` more than once.
PRICED = raw_of("""
dimensions: {i: {dtype: int}}
parameters: {cost: {dims: [i]}, lb: {dims: [i]}}
variables: {p: {dims: [i], bounds: {lower: lb}}}
constraints: {c: {dims: [i], expression: p >= lb}}
objective: {sense: minimize, expression: sum(p * cost)}
""")
#: `a` and `b` are equal at two coordinates, so `x` sums to zero there.
CANCELLING = raw_of("""
dimensions: {i: {dtype: int}}
parameters: {a: {dims: [i]}, b: {dims: [i]}}
variables: {x: {dims: [i], bounds: {lower: 0, upper: 1}}, y: {dims: [i], bounds: {lower: 0, upper: 1}}}
objective: {sense: minimize, expression: sum(a * x) - sum(b * x) + sum(y)}
""")
#: `a` spells its sparsity out as zeros, as a caller handing over a dense table does.
SPELLED_ZEROS = raw_of("""
dimensions: {i: {dtype: int}, j: {dtype: int}}
parameters: {a: {dims: [i, j], missing: 0}, cost: {dims: [j], missing: 0}}
variables: {x: {dims: [j], bounds: {lower: 0, upper: 10}}}
constraints: {c: {dims: [i], expression: 'sum(a * x, over=j) >= 10'}}
objective: {sense: minimize, expression: sum(x * cost)}
""")
CONSTANT_SOURCES = {'i': [0, 1], 'floor': [6.0, 9.0]}
PRICED_SOURCES = {'i': [0, 1], 'cost': [2.0, 3.0], 'lb': [1.0, 1.0]}
ONES = [(c, 1.0) for c in range(4)]


def _floor(expression: str) -> dict:
    return override(CONSTANT_SPEC, **{'constraints.c.expression': expression})


def _priced(expression: str) -> dict:
    return override(PRICED, **{'objective.expression': expression})


class TestWhatReachesTheSolverAsACoefficient:
    """One cell of the matrix is one coefficient, however many terms wrote to it, and a zero is none."""

    @pytest.mark.parametrize(
        ('spec', 'sources', 'matrix', 'objective', 'optimum'),
        [
            pytest.param(
                BROADCAST_GROUP_SUM, BROADCAST_SOURCES, [3.0, 3.0, 5.0, 5.0], [(0, 1.0), (1, 1.0)], 6.0,
                id='a-sum-over-a-broadcast-dim-collapses-two-generators-on-one-bus',
            ),
            pytest.param(
                override(BROADCAST_GROUP_SUM, **{'variables.x.dims': ['snapshot', 'generator']}), BROADCAST_SOURCES,
                [1.0, 2.0, 1.0, 2.0, 5.0, 5.0], [(c, 1.0) for c in range(6)], 38.0,
                id='a-sum-over-a-declared-dim-keeps-a-column-per-generator',
            ),
            pytest.param(
                BROADCAST_OBJECTIVE, BROADCAST_OBJECTIVE_SOURCES, [1.0] * 3, [(c, 1111.0) for c in range(3)], 6666.0,
                id='an-objective-term-carrying-dims-is-summed-per-column-not-its-last-write',
            ),
            pytest.param(
                override(BROADCAST_OBJECTIVE, **{'objective.expression': 'sum(y * floor)'}),
                BROADCAST_OBJECTIVE_SOURCES, [1.0] * 3, [(0, 1.0), (1, 2.0), (2, 3.0)], 14.0,
                id='an-objective-over-its-own-dims-keeps-its-coefficients',
            ),
            pytest.param(
                REDUCED_PRICE, REDUCED_PRICE_SOURCES, [1.0, 1.0], [(0, 6.0), (1, 6.0)], 60.0,
                id='an-objective-reduction-that-hides-a-row-per-generator',
            ),
            pytest.param(_floor('x + y >= floor'), CONSTANT_SOURCES, [1.0] * 4, ONES, 15.0, id='disjoint-variables'),
            pytest.param(_floor('x + 3 * x >= floor'), CONSTANT_SOURCES, [4.0, 4.0], ONES, 3.75, id='one-variable-twice'),
            pytest.param(_floor('x + 2 * x >= floor'), CONSTANT_SOURCES, [3.0, 3.0], ONES, 5.0, id='x-and-2x-are-3x'),
            pytest.param(PRICED, PRICED_SOURCES, [1.0, 1.0], [(0, 2.0), (1, 3.0)], 5.0, id='one-objective-term'),
            pytest.param(
                _priced('sum(p * cost) + sum(p * cost)'), PRICED_SOURCES, [1.0, 1.0], [(0, 4.0), (1, 6.0)], 10.0,
                id='two-objective-terms-summed-onto-one-column',
            ),
            pytest.param(
                _priced('sum(p) + sum(4 * p)'), PRICED_SOURCES, [1.0, 1.0], [(0, 5.0), (1, 5.0)], 10.0,
                id='an-objective-naming-a-variable-twice',
            ),
            pytest.param(
                CANCELLING, {'i': [0, 1, 2], 'a': [2.0, 3.0, 4.0], 'b': [2.0, 3.0, 1.0]},
                [], [(2, 3.0), (3, 1.0), (4, 1.0), (5, 1.0)], 0.0,
                id='objective-terms-that-cancel-on-a-column-leave-none',
            ),
        ],
    )  # fmt: skip
    def test_one_coefficient_per_cell_at_the_sum_of_what_landed_there(self, spec, sources, matrix, objective, optimum):
        """A coefficient is the sum over the dimensions its row or the objective projects away, and a zero sum is none."""
        with sps.build(spec, sources) as model:
            tables = model._built.tables
            placed = tables.matrix_chunk(0, tables.row_count).sort(ROW, COL)[COEFF].to_list()
            assert placed == matrix, 'one coefficient per (row, column), at b1 in both snapshots before b2'
            assert tables.obj.sort(COL).rows() == objective, 'one coefficient per column'
            result = model.solve()
        assert result.termination_condition == 'optimal'
        assert result.objective == pytest.approx(optimum), 'the summed coefficients are the ones solved'

    @pytest.mark.parametrize(('a', 'coefficients', 'row_lengths', 'termination'), [
        pytest.param([[1.0, 0.0, 0.0, 2.0], [0.0, 3.0, 0.0, 0.0]], [1.0, 2.0, 3.0], [2, 1], 'optimal', id='zeros'),
        pytest.param([[1.0, 1.0], [0.0, 0.0]], [1.0, 1.0], [2, 0], 'infeasible', id='a-row-of-only-zeros'),
    ])  # fmt: skip
    def test_a_coefficient_of_zero_is_not_handed_to_the_solver(self, a, coefficients, row_lengths, termination):
        """Absence and a spelled-out zero say the same, and zeros are pruned after termless rows are dropped, so `0 >= 10` stays."""
        j = list(range(len(a[0])))
        table = pl.DataFrame({'i': np.repeat([0, 1], len(j)), 'j': j * 2, 'value': [v for r in a for v in r]})
        with sps.build(
            SPELLED_ZEROS, {'i': [0, 1], 'j': j, 'a': table, 'cost': [0.0, 5.0] + [0.0] * (len(j) - 2)}
        ) as model:
            tables = model._built.tables
            assert list(tables.matrix[COEFF]) == coefficients, 'the zero coefficients never reach the matrix'
            assert list(np.diff(tables.row_starts)) == row_lengths, 'every row is kept, an all-zero one owning none'
            assert tables.obj.rows() == [(1, 5.0)], 'a cost of zero and no cost at all are the same instruction'
            assert model.solve().termination_condition == termination, 'a row asserting 0 >= 10 is infeasible'

    def test_a_quadratic_row_of_only_zeros_stays_the_infeasibility_it_is(self):
        """`0·x·y >= 10` is as infeasible as `0·x >= 10`, so a row of only zero pairs is still built."""
        spec = raw_of("""
        dimensions: {i: {dtype: int}}
        parameters: {a: {dims: [i]}}
        variables: {x: {dims: [], bounds: {lower: 0, upper: 10}}, y: {dims: [], bounds: {lower: 0, upper: 10}}}
        constraints: {c: {dims: [i], expression: a * x * y >= 10}}
        objective: {sense: minimize, expression: x + y}
        """)
        with sps.build(spec, {'i': [0, 1], 'a': [1.0, 0.0]}) as model:
            assert model._built.tables.row_count == 2, 'the all-zero quadratic row was dropped instead of kept'
            assert model._built.tables.qmatrix.height == 1, 'the zero pair reached the quadratic matrix'

    @pytest.mark.parametrize(('reads', 'removes'), [
        pytest.param((), False, id='no-condition'),
        pytest.param(('a',), False, id='a-condition-that-keeps-every-coordinate'),
        pytest.param(('a',), True, id='a-condition-on-a'),
        pytest.param(('b',), True, id='a-condition-on-b'),
        pytest.param(('c',), True, id='a-condition-on-c'),
        pytest.param(('a', 'b'), True, id='a-condition-on-a-and-b'),
        pytest.param(('a', 'c'), True, id='a-condition-on-a-and-c'),
    ])  # fmt: skip
    @pytest.mark.parametrize(('dims', 'expression', 'where'), [
        pytest.param(['b', 'c'], 'sum(x, over=a) <= 1', None, id='summed-over-the-first'),
        pytest.param(['a', 'c'], 'sum(x, over=b) <= 1', None, id='summed-over-the-middle'),
        pytest.param(['c', 'a'], 'sum(x, over=b) <= 1', None, id='rows-in-another-order'),
        pytest.param(['a', 'b'], 'sum(x, over=c) <= 1', None, id='summed-over-the-last'),
        pytest.param(['b'], 'sum(x, over=[a, c]) <= 1', None, id='summed-over-two'),
        pytest.param(['c'], 'sum(x, over=[a, b]) <= 1', None, id='summed-over-two-next-to-each-other'),
        pytest.param([], 'sum(x) <= 1', None, id='summed-over-every-dimension'),
        pytest.param(['c', 'a', 'b'], 'x <= 1', None, id='not-summed'),
        pytest.param(['b', 'c'], '1 <= sum(x, over=a)', None, id='on-the-right'),
        pytest.param(['b', 'c'], '-sum(x, over=a) >= -1', None, id='negated'),
        pytest.param(['b', 'c'], 'sum(x, over=a) + sum(x, over=a) <= 1', None, id='twice'),
        pytest.param(['b', 'c'], 'sum(x, over=[a, b]) <= cap', None, id='a-term-over-fewer-dimensions'),
        pytest.param(['b', 'c'], 'sum(x, over=a) <= 1', 'open', id='a-condition-on-the-rows'),
        pytest.param(['b', 'c'], 'sum(2 * x, over=a) <= 1', None, id='scaled'),
    ])  # fmt: skip
    def test_a_computed_constraint_has_the_matrix_joining_and_sorting_give(
        self, monkeypatch, dims, expression, where, reads, removes
    ):
        """Whatever the variable's condition reads, the coefficients computed in row order are the ones joining and sorting give."""
        constraint = {'dims': dims, 'expression': expression} | ({'where': where} if where else {})
        spec, sources = _abc('level' if reads else None, reads, lambda k: not removes or sum(k) % 3 != 0, constraint)

        def matrix() -> pl.DataFrame:
            with sps.build(spec, sources) as model:
                return model._built.tables.matrix

        computed = matrix()
        monkeypatch.setattr(Term, 'signed_variable', property(lambda self: None))
        joined = matrix()
        assert joined.height, 'the constraint placed no coefficient, so the comparison holds nothing'
        assert computed.equals(joined), f'the computed coefficients differ from the joined ones:\n{computed}\n{joined}'

    @pytest.mark.parametrize(('reads', 'removes', 'expected'), [
        pytest.param((), False, 60, id='no-condition'),
        pytest.param(('b',), False, 60, id='a-condition-on-the-rows-that-keeps-every-coordinate'),
        pytest.param(('a',), True, 40, id='a-condition-on-what-the-sum-removes'),
    ])  # fmt: skip
    @pytest.mark.parametrize('expression', [
        pytest.param('sum(x, over=a) <= 1', id='on-the-left'),
        pytest.param('1 >= sum(x, over=a)', id='on-the-right'),
        pytest.param('-sum(x, over=a) >= -1', id='negated'),
        pytest.param('sum(-x, over=a) >= -1', id='negated-under-the-sum'),
    ])  # fmt: skip
    def test_a_sum_of_a_bare_variable_is_computed_not_joined_and_sorted(
        self, spy, expression, reads, removes, expected
    ):
        """`sum(x, over=a)` on every `(b, c)`, on either side or under a minus, skips the step that joins and sorts terms."""
        constraint = {'dims': ['b', 'c'], 'expression': expression}
        spec, sources = _abc('level' if reads else None, reads, lambda k: not removes or k[0] != 1, constraint)
        stacked = spy(Assembly, '_linear_query')
        with sps.build(spec, sources) as model:
            assert model._built.tables.matrix.height == expected, 'one coefficient for each column of x'
        assert stacked == [], 'the sum went through the step that joins and sorts terms'

    @pytest.mark.parametrize('reads', [
        pytest.param(('a',), id='a-condition-on-the-first'),
        pytest.param(('a', 'c'), id='a-condition-on-two-apart'),
        pytest.param(('a', 'b', 'c'), id='a-condition-on-every-dimension'),
    ])  # fmt: skip
    def test_a_row_computed_from_its_coordinate_is_the_row_its_index_table_holds(self, monkeypatch, reads):
        """A constraint built at every coordinate computes the row of a linear or a quadratic term, the row a join gives."""
        where = 'level > 1 OR level <= 1'
        spec, sources = _abc(where, reads, _odd, _coupled(where), y=True)

        def coefficients() -> tuple[pl.DataFrame, pl.DataFrame]:
            with sps.build(spec, sources) as model:
                assert model._built.constraints['c'].present is None, 'the condition keeps every coordinate'
                return model._built.tables.matrix, model._built.tables.qmatrix

        computed = coefficients()
        monkeypatch.setattr(indices.Placement, 'dense', property(lambda self: False))
        for part, by_coordinate, by_join in zip(('linear', 'quadratic'), computed, coefficients(), strict=True):
            assert by_join.height, f'the constraint placed no {part} coefficient, so the comparison holds nothing'
            assert by_coordinate.equals(by_join), f'the {part} rows computed differ:\n{by_coordinate}\n{by_join}'

    def test_a_sum_of_a_variable_with_no_column_lists_no_position(self, spy):
        """Listing positions over its other dimensions first would hold their whole product in memory (#2339)."""
        spec, sources = _abc(constraint={'dims': ['a'], 'expression': 'sum(x, over=[b, c]) <= 1'})
        listed = spy(Positions, 'grid')
        with sps.build(spec, sources | {'c': []}) as model:
            assert model._built.constraints['c'].height == 3, 'a row for each `a`, with nothing on it'
            assert model._built.tables.matrix.height == 0, 'x has no column, so no coefficient'
        assert listed == [], 'positions were listed for a variable that has no column'

    @pytest.mark.parametrize('ends', [
        pytest.param(('b0', 'b1'), id='two-lines-with-distinct-endpoints'),
        pytest.param(('b0', 'b0'), id='a-line-that-leaves-and-arrives-at-one-bus'),
    ])  # fmt: skip
    def test_two_sums_of_one_variable_collide_only_where_the_coordinates_meet(self, ends):
        """`by=to` and `by=from` reach one cell only on a line to itself, where `+f - f` lands twice and collapses."""
        spec = raw_of("""
        dimensions: {snapshot: {dtype: int, ordered: true}, bus: {dtype: str}, line: {}}
        relations: {from: {key: line, values: bus}, to: {key: line, values: bus}}
        parameters: {cap: {dims: [line]}, load: {dims: [snapshot, bus]}}
        variables: {f: {dims: [snapshot, line], bounds: {lower: 0, upper: cap}}}
        constraints:
          balance: {dims: [snapshot, bus], expression: 'sum(f, over=line, by=to[bus]) - sum(f, over=line, by=from[bus]) == load'}
        objective: {sense: minimize, expression: sum(f)}
        """)
        lines, load = (
            ['l0', 'l1'],
            pl.DataFrame({'snapshot': [0, 0, 1, 1], 'bus': ['b0', 'b1'] * 2, 'value': [0.0] * 4}),
        )
        sources = {'snapshot': [0, 1], 'bus': ['b0', 'b1'], 'line': lines, 'cap': [10.0, 10.0], 'load': load}
        sources |= {'from': pl.DataFrame({'line': lines, 'bus': ['b0', ends[0]]})}
        sources |= {'to': pl.DataFrame({'line': lines, 'bus': ['b1', ends[1]]})}
        with sps.build(spec, sources) as model:
            built = model._built
            balance = Spec(**spec).program.constraints['balance']
            terms = QueryBuilder(Scope(built.program, built.attached, built.variables)).expression(balance.lhs, 'test')
            assert len(terms.linear) == 2, 'two sums of `f`, one by `to` and one by `from`'
            cells = built.tables.matrix_chunk(0, built.tables.row_count).select(ROW, COL)
            assert cells.height == cells.unique().height, 'a cell reached the sinks twice'


# --- the positional handoff ---

#: A bound dense over `p`'s dimensions, so alignment is read by position rather than by join (`positional.bound`).
DENSE_BOUND = raw_of("""
dimensions: {t: {dtype: int, ordered: true}, n: {dtype: str}}
parameters: {avail: {dims: [t, n]}, cost: {dims: [n]}}
variables: {p: {dims: [t, n], bounds: {lower: 0, upper: avail}}}
constraints: {cap: {dims: [t], expression: 'sum(p, over=n) <= 100'}}
objective: {sense: maximize, expression: sum(p * cost)}
""")
#: Out of order on purpose, so a positional attach that skipped the sort pairs a coordinate with another's bound.
SHUFFLED_BOUND = pl.DataFrame({'t': [2, 0, 1, 2, 0, 1], 'n': [*'bbaaab'], 'value': [6.0, 2.0, 3.0, 5.0, 1.0, 4.0]})
DENSE_SOURCES = {'t': [0, 1, 2], 'n': ['a', 'b'], 'cost': [1.0, 1.0], 'avail': SHUFFLED_BOUND}
FLAT = override(DENSE_BOUND, **{'dimensions': {'n': {'dtype': 'str'}}, 'parameters.avail.dims': ['n']})
FLAT = override(FLAT, **{'variables.p.dims': ['n'], 'constraints.cap.dims': []})
SCALAR = raw_of("""
parameters: {cap: {dims: []}}
variables: {x: {dims: [], bounds: {lower: 0, upper: cap}}}
objective: {sense: maximize, expression: x}
""")
EVERY_P = [('a', 0, 1.0), ('a', 1, 3.0), ('a', 2, 5.0), ('b', 0, 2.0), ('b', 1, 4.0), ('b', 2, 6.0)]


class TestThePositionalHandoff:
    """The sink is handed positions, not an index column, and position is the whole contract."""

    def test_a_solution_is_read_back_in_index_order_without_sorting_for_it(self):
        """An ``arange`` for a solver vector reads back ascending, and the plan that reads it holds no sort."""
        spec = raw_of("""
        dimensions: {t: {dtype: int, ordered: true}, g: {dtype: str}}
        parameters: {cap: {dims: [g]}, load: {dims: [t]}}
        variables: {p: {dims: [t, g], where: cap > 0, bounds: {lower: 0, upper: cap}}}
        constraints: {meet: {dims: [t], where: load > 0, expression: 'sum(p, over=g) >= load'}}
        objective: {sense: minimize, expression: 'sum(sum(p, over=g), over=t)'}
        """)
        sources = {'t': [0, 1, 2, 3], 'g': ['a', 'b', 'c'], 'cap': [5.0, 0.0, 7.0], 'load': [1.0, 0.0, 2.0, 3.0]}
        with sps.build(spec, sources) as model:
            primal = pl.Series('value', np.arange(model._built.tables.column_count, dtype=np.float64))
            dual = pl.Series('value', np.arange(model._built.tables.row_count, dtype=np.float64))
            primals, duals, _ = readback.read_back(model._built, primal, dual, None)
            assert 'SORT' not in primals['p'].explain(optimized=False), 'assigning the solver indices ordered this'
            assert primals['p'].collect()['value'].to_list() == list(range(len(primal))), 'primal not in index order'
            assert duals['meet'].collect()['value'].to_list() == list(range(len(dual))), 'dual not in index order'

    @pytest.mark.parametrize('length', [2, 5], ids=['short', 'long'])
    def test_a_solver_vector_that_does_not_span_the_model_is_refused(self, monkeypatch, length):
        """A short or a long vector is another model's answer, refused by the base's `run` for whichever sink."""

        class Crooked(Highs):
            def _primal(self):
                return pl.Series('value', [*super()._primal(), *([0.0] * length)]).head(length)

        monkeypatch.setitem(SOLVERS, 'highs', Crooked)
        refused = pytest.raises(SpecsolveError, match=f'returned {length} primal values for a model with 3')
        with sps.build(SOLVER_VECTOR_SPEC, SOLVER_VECTOR_LOAD) as model, refused:
            model.solve()

    def test_row_chunks_are_bounded_by_nonzeros_not_by_rows(self):
        """A chunk is sized in coefficients, which rows of 50 generators a snapshot tell apart from a size in rows."""
        gens = pd.DataFrame({'generator': [f'g{i}' for i in range(50)], 'p_max': 10.0, 'cost': np.arange(1.0, 51.0)})
        load = pd.DataFrame({'snapshot': np.arange(4), 'value': 100.0})
        tables = build_program(relational_dispatch_program(), relational_dispatch_sources(gens, load)).tables
        assert tables.matrix.height == 50 * 4

        def widest(spans):
            return max(int(tables.row_starts[hi] - tables.row_starts[lo]) for lo, hi in spans)

        assert widest(tables._spans(100)) <= 100
        assert widest(ranges(tables.row_count, 100, 1.0)) == 50 * 4, (
            'the same budget spent as if a row cost one element puts every coefficient in one chunk'
        )

    @pytest.mark.parametrize(
        ('total', 'budget', 'width'),
        [(0, 100, 1.0), (1, 100, 1.0), (10, 3, 1.0), (10, 100, 1.0), (10, 3, 7.0), (10, 3, 0.25), (10, 1, 1e9)],
    )
    def test_chunk_ranges_are_contiguous_gapless_and_cover_everything(self, total, budget, width):
        """``addCols`` and ``addRows`` append, so the ranges are ordered, consecutive and gapless at every size."""
        got = list(ranges(total, budget, width))
        assert all(lo < hi for lo, hi in got), 'an empty range means a wasted pass'
        assert [lo for lo, _ in got] == sorted(lo for lo, _ in got), 'ranges must ascend'
        assert [i for lo, hi in got for i in range(lo, hi)] == list(range(total)), 'gap, overlap, or short'
        if total:
            widest = max(hi - lo for lo, hi in got)
            assert widest * max(1.0, width) <= max(budget, max(1.0, width)), 'a chunk exceeded the budget'

    @pytest.mark.parametrize('where', [None, 'cap > 0'])
    def test_cols_is_positional_and_its_infinities_reach_each_solver_as_its_own(self, where):
        """A row of `cols` is its column index, over two dimensions, and two solvers spell an open bound differently."""
        cells = [(i, j) for i in range(4) for j in 'abc']
        values = [0.0 if where and cell == (1, 'b') else float(10 * cell[0] + ord(cell[1])) for cell in cells]
        caps = pl.DataFrame({'i': [i for i, _ in cells], 'j': [j for _, j in cells], 'value': values})
        spec = raw_of("""
        dimensions: {i: {dtype: int}, j: {dtype: str}}
        parameters: {cap: {dims: [i, j]}}
        variables: {x: {dims: [i, j], bounds: {upper: cap}}}
        constraints: {c: {dims: [i, j], expression: x <= cap}}
        objective: {sense: maximize, expression: 'sum(sum(x, over=j), over=i)'}
        """)
        spec = override(spec, **{'variables.x.where': where}) if where else spec
        with sps.build(spec, {'i': list(range(4)), 'j': ['a', 'b', 'c'], 'cap': caps}) as model:
            tables = model._built.tables
            assert COL not in tables.cols.columns, 'cols carries an index it does not need'
            assert tables.cols.height == tables.column_count
            indexed = model._built.variables['x'].table.collect().sort(COL)
            raw = caps.with_columns(pl.col('j').cast(indexed['j'].dtype))
            expected = indexed.join(raw, on=['i', 'j'], how='left')['value'].to_list()
            assert tables.cols['ub'].to_list() == expected, 'a bound is attached to the wrong column'
            first, second = tables.dense_columns(1e30).lb, tables.dense_columns(1e100).lb
            assert list(first) == [-1e30] * tables.column_count, "the first solver's infinity"
            assert list(second) == [-1e100] * tables.column_count, "the second solver got the first solver's infinity"
            assert tables.cols['lb'].is_infinite().all(), 'the projection edited the model, which lost its infinities'
            assert model.solve().is_ok, 'an open bound survives the handoff'

    @pytest.mark.parametrize(
        ('spec', 'sources', 'aligned', 'optimum', 'primal'),
        [
            pytest.param(
                FLAT, {'n': ['a', 'b', 'c'], 'avail': [1.0, 2.0, 3.0], 'cost': [1.0, 1.0, 1.0]}, True, 6.0,
                [('a', 1.0), ('b', 2.0), ('c', 3.0)], id='a-bound-a-row-a-coordinate-is-attached-by-position',
            ),
            pytest.param(
                DENSE_BOUND, DENSE_SOURCES, True, 21.0, EVERY_P,
                id='the-positional-attach-sorts-rather-than-trusting-the-source-order',
            ),
            pytest.param(
                override(DENSE_BOUND, **{'variables.p.where': 't > 0'}), DENSE_SOURCES, False, 18.0, EVERY_P[1:3] + EVERY_P[4:],
                id='a-condition-keeps-the-join',
            ),
            pytest.param(
                override(DENSE_BOUND, **{'parameters.avail.missing': 'absent'}),
                DENSE_SOURCES | {'avail': SHUFFLED_BOUND.head(5)}, False, 114.0, None,
                id='a-sparse-bound-keeps-the-join',
            ),
            pytest.param(SCALAR, {'cap': 7.5}, True, 7.5, [(7.5,)], id='a-scalar-bound-is-read-by-position'),
        ],
    )  # fmt: skip
    def test_a_bound_dense_over_the_product_is_attached_by_position_not_joined(
        self, spy, spec, sources, aligned, optimum, primal
    ):
        """Where the two sides are row for row, the bound is attached in index order; linopy and the LP file agree."""
        decided = spy(positional, 'bound', lambda out, *args: out is not None, returned=True)
        with differential(spec, sources, lp=True) as run:
            name = next(iter(spec['variables']))
            table = run.result.primal(name)
            by = [c for c in table.columns if c != 'value']
            assert run.result.objective == pytest.approx(optimum, rel=RTOL), 'every variable at its own bound'
            if primal is not None:
                assert (table.sort(by) if by else table).rows() == primal, 'each coordinate got its own bound'
        assert decided == [aligned], 'whether the one bound was read by position'

    def test_a_table_as_tall_as_its_product_that_misses_a_coordinate_is_refused_rather_than_read(self):
        """`encoded` refuses a repeated coordinate, so only a caller of the engine can hold one; read by position, the gap would take another's bound."""
        program = sps.check(
            raw_of("""
            dimensions: {i: {dtype: int}}
            parameters: {a: {dims: [i]}}
            variables: {x: {dims: [i], bounds: {upper: a}}}
            objective: {sense: maximize, expression: sum(x)}
            """)
        )
        data = AttachedSources(
            parameters={'a': pl.LazyFrame({'i': [0, 0, 2], 'value': [1.0, 2.0, 3.0]})},
            dimensions={'i': Dimension.of('i', pl.Series('i', [0, 1, 2]))},
            relations={},
            parameter_rows={'a': 3},
            program=program,
        )
        assert data.is_dense('a'), 'a table of three rows over three labels is taken for whole'
        with pytest.raises(SpecsolveError, match="parameter 'a' is as tall as the product"):
            positional.parameter_values(Scope(program, data, {}), 'a')


# --- collapsing a share ---


def _share(keys: tuple[str, ...], cells: list[tuple[int, ...]], coefficients: list[float]) -> pl.DataFrame:
    """A stacked share: one row per cell, its *keys* as solver indices, beside its coefficient."""
    columns = {key: pl.Series([cell[i] for cell in cells], dtype=pl.Int64) for i, key in enumerate(keys)}
    return pl.DataFrame(columns | {COEFF: pl.Series(coefficients, dtype=pl.Float64)})


def _random_share(keys: tuple[str, ...], height: int, width: int, seed: int) -> pl.DataFrame:
    """A shuffled share over few enough cells that most repeat, some to a sum of zero, in whole coefficients."""
    rng = np.random.default_rng(seed)
    cells = [tuple(int(v) for v in rng.integers(0, width, len(keys))) for _ in range(height)]
    return _share(keys, cells, [float(v) for v in rng.integers(-3, 4, height)])


LINEAR = (ROW, COL)
QUADRATIC = (ROW, COL_L, COL_R)


class TestCollapsingAShare:
    @pytest.mark.parametrize(('stacked', 'keys'), [
        pytest.param(_share(LINEAR, [(0, 1), (0, 2), (1, 0)], [1.0, 2.0, 3.0]), LINEAR, id='in-order'),
        pytest.param(_share(LINEAR, [(1, 0), (0, 2), (0, 1)], [3.0, 2.0, 1.0]), LINEAR, id='out-of-order'),
        pytest.param(_share(LINEAR, [(0, 1), (0, 1), (1, 0)], [1.0, 2.0, 3.0]), LINEAR, id='a-repeat-in-order'),
        pytest.param(_share(LINEAR, [(1, 0), (0, 1), (1, 0), (0, 1), (1, 0)], [1.0, 2.0, 4.0, 8.0, 16.0]), LINEAR, id='repeats-out-of-order-one-three-times'),
        pytest.param(_share(LINEAR, [(0, 1), (2, 0), (0, 1)], [1.5, 2.0, -1.5]), LINEAR, id='a-pair-that-cancels'),
        pytest.param(_share(LINEAR, [(2, 0), (0, 1), (1, 1)], [1.0, 0.0, 2.0]), LINEAR, id='a-zero-before-any-sum'),
        pytest.param(_share(LINEAR, [(0, 0), (0, 0)], [1.0, -1.0]), LINEAR, id='every-cell-cancels'),
        pytest.param(_random_share(LINEAR, 2_000, 30, seed=0), LINEAR, id='a-shuffled-stack-of-repeats'),
        pytest.param(_random_share(QUADRATIC, 2_000, 10, seed=1), QUADRATIC, id='a-shuffled-quadratic-stack'),
    ])  # fmt: skip
    def test_a_share_collapses_to_what_a_sort_and_a_group_by_give(self, stacked: pl.DataFrame, keys) -> None:
        """The collapse sums the runs its key order lays side by side, so it must match a group-by over them."""
        nonzero = pl.col(COEFF) != 0
        expected = stacked.filter(nonzero).group_by(*keys).agg(pl.col(COEFF).sum()).sort(*keys).filter(nonzero)
        share, _ = _collapsed_share(stacked, _share_facts(stacked.lazy(), keys).collect().row(0, named=True), keys)
        assert share.equals(expected), 'each cell once, in key order, at the sum of its coefficients, and no zero'

    @pytest.mark.parametrize(
        'largest',
        [pytest.param(2**20, id='the-keys-fit-one-integer'), pytest.param(2**31 - 1, id='three-keys-overflow-one')],
    )
    def test_a_share_sorts_into_key_order_whether_or_not_its_keys_fit_one_integer(self, largest: int) -> None:
        """Three solver indices near 2^31 have no common base under 2^63, so that share sorts on its columns."""
        rng = np.random.default_rng(0)
        share = pl.DataFrame({key: rng.integers(0, largest, 1_000) for key in QUADRATIC} | {COEFF: rng.random(1_000)})
        ordered = _sorted_query(share.lazy(), QUADRATIC, [share.get_column(k).max() for k in QUADRATIC]).collect()
        assert ordered.equals(share.sort(*QUADRATIC)), 'the share comes back in (row, col_l, col_r) order'


# --- where the lanes differ by design ---


class TestWhereTheLanesDifferByDesign:
    @pytest.mark.parametrize('expression', [
        pytest.param('sum(x * k + d, over=t) >= load', id='sum-over'),
        pytest.param('sum(sum(x * k + d, over=t, by=r_of[r]), over=r) >= load', id='sum-by'),
        pytest.param('sum(shift(x * k + d, along=t, offset=1, edge=0), over=t) >= load', id='shift'),
        pytest.param('sum(sum_back(x * k + d, along=t, window=2), over=t) >= load', id='sum-back'),
    ])  # fmt: skip
    def test_a_constant_beside_a_term_is_a_lane_gap_not_a_language_error(self, expression):
        """`check` passes and linopy builds it, so the refusal names the rewrite and is no `LanguageError` (#1137)."""
        spec = raw_of("""
        dimensions: {t: {dtype: int, ordered: true}, r: {dtype: str}}
        relations: {r_of: {key: t, values: r}}
        parameters: {k: {dims: [t]}, d: {dims: []}, load: {dims: []}}
        variables: {x: {dims: [t], where: t != 2, bounds: {lower: 0}}}
        objective: {sense: minimize, expression: 'sum(x, over=t)'}
        """) | {'constraints': {'bal': {'dims': [], 'expression': expression}}}
        sources = {'k': [1.0, 1.0, 1.0], 'load': 10.0, 't': [0, 1, 2], 'd': 1.0, 'r': ['n', 's']}
        sources |= {'r_of': pl.DataFrame({'t': [0, 1, 2], 'r': ['n', 'n', 's']})}
        sps.check(spec)
        with pytest.raises(SpecsolveError) as refusal:
            sps.solve(spec, sources)
        assert "constraint 'bal'" in str(refusal.value), 'a refusal names where in the file it happened'
        assert 'Declare the parameter over' in str(refusal.value), 'and the rewrite that reaches the same number'
        assert not isinstance(refusal.value, LanguageError), 'a lane gap is not a language error'
