"""The relational lane as such: matrix assembly, solver indices and the solver handoff, read off what a build holds.

What attaching refuses and takes, and where the lanes differ by design, are in ``frozen/relational.yaml``.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from mathspec.spec import Spec

import specsolve as sps
from specsolve._attached import AttachedSources, Dimension
from specsolve._engine import indices, positional
from specsolve._engine.assembly import _sorted_query
from specsolve._engine.scope import Scope
from specsolve._engine.terms import Term
from specsolve._names import COEFF, COL_L, COL_R, ROW
from specsolve._sinks import SOLVERS
from specsolve._sinks.highs import Highs
from specsolve._sinks.tables import ranges
from specsolve._sources import tidy_sources
from specsolve.errors import DataError, LanguageError, SpecsolveError
from tests.conftest import SOLVER_VECTOR_LOAD, SOLVER_VECTOR_SPEC, override
from tests.fixtures import raw_of


class TestWhatBindRefusesAndWhatItTakes:
    def test_a_parquet_labels_table_short_of_its_column_is_refused_by_name(self, tmp_path):
        spec = raw_of("""
        dimensions: {g: {dtype: str}}
        parameters: {p_max: {dims: [g]}}
        variables: {x: {dims: [g], bounds: {lower: 0, upper: p_max}}}
        objective: {sense: maximize, expression: sum(x)}
        """)
        given = {'g': {'gg': ['w', 's']}, 'p_max': {'g': ['w', 's'], 'value': [5.0, 5.0]}}
        paths = {key: str(tmp_path / f'{key}.parquet') for key in given}
        for key, path in paths.items():
            pl.DataFrame(given[key]).write_parquet(path)
        with pytest.raises(DataError, match="without a 'g' column"):
            tidy_sources(Spec(**spec).program, paths)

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


class TestWhatReachesTheSolverAsACoefficient:
    def test_a_computed_constraint_has_the_matrix_joining_and_sorting_give(self, monkeypatch):
        """A sum over two dimensions apart, of a variable whose condition reads both, computed in row order."""
        spec = raw_of("""
        dimensions: {a: {dtype: int}, b: {dtype: int}, c: {dtype: int}}
        parameters: {level: {dims: [a, c], dtype: bool, missing: false}}
        variables: {x: {dims: [c, a, b], where: level, bounds: {lower: 0}}}
        constraints: {c: {dims: [b], expression: 'sum(x, over=[a, c]) <= 1'}}
        objective: {sense: minimize, expression: sum(x)}
        """)
        level = pl.DataFrame([{'a': a, 'c': c, 'value': (a + c) % 3 != 0} for a in range(3) for c in range(5)])
        sources = {'a': [0, 1, 2], 'b': [0, 1, 2, 3], 'c': [0, 1, 2, 3, 4], 'level': level}

        def matrix() -> pl.DataFrame:
            with sps.build(spec, sources) as model:
                return model._built.tables.matrix

        computed = matrix()
        monkeypatch.setattr(Term, 'signed_variable', property(lambda self: None))
        joined = matrix()
        assert joined.height, 'the constraint placed no coefficient, so the comparison holds nothing'
        assert computed.equals(joined), f'the computed coefficients differ from the joined ones:\n{computed}\n{joined}'

    @pytest.mark.parametrize('largest', [
        pytest.param(2**20, id='the-keys-fit-one-integer'),
        pytest.param(2**31 - 1, id='three-keys-overflow-one'),
    ])  # fmt: skip
    def test_a_share_sorts_into_key_order_whether_or_not_its_keys_fit_one_integer(self, largest: int) -> None:
        """Three solver indices near 2^31 have no common base under 2^63, so that share sorts on its columns."""
        keys = (ROW, COL_L, COL_R)
        rng = np.random.default_rng(0)
        share = pl.DataFrame({key: rng.integers(0, largest, 1_000) for key in keys} | {COEFF: rng.random(1_000)})
        ordered = _sorted_query(share.lazy(), keys, [share.get_column(k).max() for k in keys]).collect()
        assert ordered.equals(share.sort(*keys)), 'the share comes back in (row, col_l, col_r) order'


class TestThePositionalHandoff:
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

    @pytest.mark.parametrize(
        ('total', 'budget', 'width'),
        [(0, 100, 1.0), (1, 100, 1.0), (10, 3, 1.0), (10, 100, 1.0), (10, 3, 7.0), (10, 3, 0.25), (10, 1, 1e9)],
    )
    def test_chunk_ranges_are_contiguous_gapless_and_cover_everything(self, total, budget, width):
        """``addCols`` and ``addRows`` append, so the ranges are ordered, consecutive and gapless at every size."""
        got = list(ranges(total, budget, width))
        assert all(lo < hi for lo, hi in got), 'an empty range means a wasted pass'
        assert [i for lo, hi in got for i in range(lo, hi)] == list(range(total)), 'gap, overlap, or short'
        if total:
            widest = max(hi - lo for lo, hi in got)
            assert widest * max(1.0, width) <= max(budget, max(1.0, width)), 'a chunk exceeded the budget'

    def test_a_table_as_tall_as_its_product_that_misses_a_coordinate_is_refused_rather_than_read(self):
        """Only a caller of the engine can hold a repeated coordinate; read by position, the gap takes another's bound."""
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


class TestWhereTheLanesDifferByDesign:
    @pytest.mark.parametrize('expression', [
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


def _under_a_condition(where: str | None, reads: tuple[str, ...]) -> tuple[dict, dict]:
    """`x` and the constraint `c` over ``(a, b, c)`` under *where*, which reads `level` over *reads*.

    `level` is 1 or 2, by the parity of the coordinate's sum, so ``level > 1`` keeps half the coordinates.
    """
    sizes = {'a': 3, 'b': 4, 'c': 5}
    entry = {'dims': ['c', 'a', 'b']} | ({'where': where} if where else {})
    spec = {
        'dimensions': {d: {'dtype': 'int'} for d in sizes},
        'parameters': {'level': {'dims': list(reads)}} if where else {},
        'variables': {'x': entry | {'bounds': {'lower': 0}}, 'y': {'dims': ['a', 'b', 'c'], 'bounds': {'lower': 0}}},
        'constraints': {'c': entry | {'expression': 'x + 2 * y + x * y <= 1'}},
        'objective': {'sense': 'minimize', 'expression': 'sum(x) + sum(y)'},
    }
    sources: dict[str, object] = {d: list(range(n)) for d, n in sizes.items()}
    if where:
        sources['level'] = pl.DataFrame(
            [
                dict(zip(reads, k, strict=True)) | {'value': 1.0 + sum(k) % 2}
                for k in np.ndindex(*(sizes[d] for d in reads))
            ]
        )
    return spec, sources


class TestTheIndexSpace:
    @pytest.mark.parametrize(
        ('where', 'read', 'rows'),
        [
            pytest.param(None, {'b'}, 30, id='no-condition-of-its-own'),
            pytest.param('level > 1', {'b'}, 30, id='the-condition-its-variable-has'),
            pytest.param('share > 1', {'a', 'b'}, 20, id='a-condition-on-another-dimension'),
        ],
    )
    def test_a_constraint_its_terms_narrow_is_indexed_over_the_dimensions_they_and_its_condition_read(
        self, where: str | None, read: set[str], rows: int, monkeypatch: pytest.MonkeyPatch
    ):
        """A row whose terms are all absent is not built, and an absent `x` reads only `b`: the rows are the survivors over the dimensions read, once per coordinate of the rest, and the full product is never narrowed."""
        spec, sources = _under_a_condition('level > 1', ('b',))
        spec['parameters']['share'] = {'dims': ['a']}
        sources['share'] = pl.DataFrame({'a': [0, 1, 2], 'value': [1.0, 2.0, 3.0]})
        spec['constraints']['c'] = {'dims': ['a', 'b', 'c'], 'expression': 'x <= 1'} | (
            {'where': where} if where else {}
        )
        narrowed: list[set[str]] = []
        real = indices.where_present

        def recording(table: pl.LazyFrame, presences: object) -> pl.LazyFrame:
            narrowed.append({'a', 'b', 'c'} & set(table.collect_schema().names()))
            return real(table, presences)

        def index_table() -> pl.DataFrame:
            with sps.build(spec, sources) as model:
                return model._built.constraints['c'].table.collect()

        monkeypatch.setattr(indices, 'where_present', recording)
        built = index_table()
        assert narrowed == [read], (
            'the presence narrowed the dimensions it and the condition read, not the product of all'
        )
        assert built.height == rows, 'the survivors over the dimensions read, at each coordinate of the rest'

        monkeypatch.setattr(indices, '_condition_dims', lambda dims, condition, presences=(): dims)
        assert built.equals(index_table()), 'the index table narrowing the full product gives'
