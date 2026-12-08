"""The query builder is lazy: a program node goes in and a query comes out, no row read, from the inside: these tests patch a function or read a private name."""

from __future__ import annotations

import polars as pl
import pytest
from mathspec import program

from specsolve._attached import AttachedSources, Dimension
from specsolve._engine.conditions import narrowed
from specsolve._engine.indices import Placement
from specsolve._engine.queries import QueryBuilder
from specsolve._engine.scope import Scope
from specsolve._engine.terms import Presence
from specsolve._names import COL

P = program.VariableReference('p', dims=('generator', 'snapshot'))
AVAILABLE = program.Mask(program.ParameterComparison('available', '>', 0.0, ('generator',)))
OVER = ('snapshot', 'generator')

PROGRAM = program.Program(
    parameters={'available': program.Parameter(('generator',))},
    variables={'p': program.Variable(OVER)},
    constraints={},
    objective=program.Objective('minimize', P),
    dimensions={'snapshot': program.Dimension(ordered=True), 'generator': program.Dimension()},
)
#: The data a query is written against: schemas only, no rows.
ATTACHED = AttachedSources(
    parameters={'available': pl.LazyFrame(schema={'generator': pl.String, 'value': pl.Float64})},
    dimensions={
        'snapshot': Dimension('snapshot', pl.Series(range(24), dtype=pl.Int64), None),
        'generator': Dimension('generator', pl.Series(['g0', 'g1', 'g2']), None),
    },
    relations={},
    parameter_rows={},
    program=PROGRAM,
    given={},
)
PLACED = Placement(OVER, pl.LazyFrame(schema={'snapshot': pl.Int64, 'generator': pl.String, COL: pl.Int64}), 0, 0, None)
SCOPE = Scope(PROGRAM, ATTACHED, {'p': PLACED})


class TestWhatAQueryHolds:
    def test_a_quadratic_product_in_an_affine_position_is_an_invariant(self):
        with pytest.raises(AssertionError, match='quadratic product in an affine position'):
            QueryBuilder(SCOPE).expression(program.Multiply(P, P, dims=P.dims), 'test')

    def test_a_table_without_a_condition_cross_joins_its_dim_tables_beside_their_positions(self):
        table = narrowed(SCOPE, OVER, None)
        plan = table.explain(optimized=False)
        positions = [c for d in OVER for c in (d, f'__position {d}__')]
        assert table.collect_schema().names()[: len(positions)] == positions, 'each label beside its position'
        assert 'CROSS' in plan
        assert 'FILTER' not in plan, 'nothing to filter without a condition'

    @pytest.mark.parametrize(('held', 'claims'), [
        pytest.param(['g0'], [{'snapshot': [0, 1]}], id='one-region-over-another-dimension'),
        pytest.param(['g0', 'g2'], [{'generator': ['g1']}], id='one-region-over-the-same-dimension'),
        pytest.param([], [{'snapshot': [3]}, {'generator': ['g0', 'g1']}], id='two-nested-regions-nothing-held'),
    ])  # fmt: skip
    def test_a_presence_outside_its_regions_admits_what_its_complement_written_out_would(self, held, claims):
        unclaimed = tuple(Presence(pl.LazyFrame(c), tuple(c), of=('condition', AVAILABLE)) for c in claims)
        presence = Presence(
            pl.LazyFrame({'generator': held}, schema={'generator': pl.String}), ('generator',), unclaimed
        )
        rows = SCOPE.product(OVER).select(*OVER)
        kept = presence.narrow(rows).collect().sort(*OVER)
        assert kept.equals(presence.written_out(SCOPE).narrow(rows).collect().sort(*OVER)), (
            'the claimed form keeps the rows the written-out complement keeps, no more, none twice'
        )
        assert kept.height > 0, 'the case admits some row, so the comparison is not of two empty tables'
